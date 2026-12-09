//! Single-GPU & CPU benchmark CLI for XMSS-128 and SLH-DSA-128s signature aggregation.
//!
//! Every produced `PQ_SEAL` is independently verified via `verify_pq_seal` and checked against
//! the canonical `batch_commitment`, `sig_count`, and `common_msg_*`.

#![allow(clippy::print_stdout)]

use std::time::Instant;

use pq_signature::{
    batch_compression_count, canonical_batch_commitment, cpu_backend, fast_sign_synthetic,
    fast_sign_synthetic_slh, verify_pq_seal, BatchEntry, BatchMode, Blake3Hash, PqBackend,
    PqEngine, PqSeal, Scheme, SlhDsaSignedMessage, XmssSignedMessage, WOTS_LEN, WOTS_TARGET_STEPS,
};
use rayon::prelude::*;

const USAGE: &str = "\
Usage: pq-bench [OPTIONS]
  --scheme <xmss|slh>             Signature scheme (default: xmss)
  --count <N>                     Batch size (default: 64)
  --mode <direct|recursive|auto>  Proving mode (default: auto)
  --common-msg                    Use BatchMode::CommonMessage (static public-key root)
  --leaf-cap <N>                  Power-of-two signatures per recursive leaf
  --cuda                          Prove on a single CUDA GPU (requires --features cuda)
  --device <ID>                   CUDA device index (default: 0)
  --skip-direct-cuda              Skip DirectSeal NVRTC warmup during CUDA prepare
  --matrix                        Run the full XMSS or SLH-DSA benchmark matrix
  -h, --help                      Show this help message";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProofMode {
    Direct,
    Recursive,
    Auto,
}

struct CliConfig {
    scheme_name: String,
    count: usize,
    proof_mode: ProofMode,
    common_msg: bool,
    leaf_cap: Option<usize>,
    use_cuda: bool,
    device_id: usize,
    include_direct: bool,
    matrix: bool,
}

fn parse_args() -> Result<CliConfig, String> {
    let mut cfg = CliConfig {
        scheme_name: "xmss".to_owned(),
        count: 64,
        proof_mode: ProofMode::Auto,
        common_msg: false,
        leaf_cap: None,
        use_cuda: false,
        device_id: 0,
        include_direct: true,
        matrix: false,
    };

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{USAGE}");
                std::process::exit(0);
            }
            "--scheme" => {
                cfg.scheme_name =
                    args.next().ok_or_else(|| format!("missing value for --scheme\n{USAGE}"))?;
            }
            "--count" => {
                let raw =
                    args.next().ok_or_else(|| format!("missing value for --count\n{USAGE}"))?;
                cfg.count = raw.parse().map_err(|_| format!("invalid --count '{raw}'\n{USAGE}"))?;
            }
            "--mode" => {
                let raw =
                    args.next().ok_or_else(|| format!("missing value for --mode\n{USAGE}"))?;
                cfg.proof_mode = match raw.as_str() {
                    "direct" => ProofMode::Direct,
                    "recursive" => ProofMode::Recursive,
                    "auto" => ProofMode::Auto,
                    _ => return Err(format!("invalid --mode '{raw}'\n{USAGE}")),
                };
            }
            "--leaf-cap" => {
                let raw =
                    args.next().ok_or_else(|| format!("missing value for --leaf-cap\n{USAGE}"))?;
                cfg.leaf_cap =
                    Some(raw.parse().map_err(|_| format!("invalid --leaf-cap '{raw}'\n{USAGE}"))?);
            }
            "--device" => {
                let raw =
                    args.next().ok_or_else(|| format!("missing value for --device\n{USAGE}"))?;
                cfg.device_id =
                    raw.parse().map_err(|_| format!("invalid --device '{raw}'\n{USAGE}"))?;
            }
            "--common-msg" => cfg.common_msg = true,
            "--cuda" => cfg.use_cuda = true,
            "--skip-direct-cuda" => cfg.include_direct = false,
            "--matrix" => cfg.matrix = true,
            other => return Err(format!("unknown argument '{other}'\n{USAGE}")),
        }
    }
    Ok(cfg)
}

fn make_xmss_batch(
    height: u8,
    count: usize,
    common_msg: Option<[u8; 32]>,
) -> Vec<XmssSignedMessage> {
    (0..count)
        .into_par_iter()
        .map(|i| {
            let idx = i as u32;
            let mut sk = [0u8; 16];
            let mut pk = [0u8; 16];
            let mut r = [0u8; 16];
            let mut msg = common_msg.unwrap_or([0u8; 32]);
            sk[0..4].copy_from_slice(&idx.to_le_bytes());
            pk[0..4].copy_from_slice(&(idx + 10_000).to_le_bytes());
            r[0..4].copy_from_slice(&(idx + 20_000).to_le_bytes());
            if common_msg.is_none() {
                msg[0..4].copy_from_slice(&(idx + 30_000).to_le_bytes());
                msg[16..20].copy_from_slice(&(idx.wrapping_mul(2_654_435_761)).to_le_bytes());
            }
            let leaf_idx = (idx.wrapping_mul(131) + 7) & ((1u32 << height) - 1);
            fast_sign_synthetic::<Blake3Hash>(height, leaf_idx, sk, pk, r, msg, [0x42; 16])
        })
        .collect()
}

fn make_slh_batch(count: usize, common_msg: Option<[u8; 32]>) -> Vec<SlhDsaSignedMessage> {
    (0..count)
        .into_par_iter()
        .map(|i| {
            let idx = i as u32;
            let mut sk = [0u8; 16];
            let mut pk = [0u8; 16];
            let mut r = [0u8; 16];
            let mut msg = common_msg.unwrap_or([0u8; 32]);
            sk[0..4].copy_from_slice(&idx.to_le_bytes());
            pk[0..4].copy_from_slice(&(idx + 50_000).to_le_bytes());
            r[0..4].copy_from_slice(&(idx + 60_000).to_le_bytes());
            if common_msg.is_none() {
                msg[0..4].copy_from_slice(&(idx + 70_000).to_le_bytes());
                msg[16..20].copy_from_slice(&(idx.wrapping_mul(2_654_435_761)).to_le_bytes());
            }
            fast_sign_synthetic_slh::<Blake3Hash>(sk, pk, r, msg, [0x7e; 16])
        })
        .collect()
}

fn run_and_verify<B: PqBackend + Sync>(
    engine: &PqEngine,
    backend: &B,
    label: &str,
    scheme_label: &str,
    entries: &[BatchEntry],
    case_mode: BatchMode,
    cap: usize,
    prove: impl FnOnce(&B) -> Result<PqSeal, String>,
) -> Result<(), String> {
    let is_common = matches!(case_mode, BatchMode::CommonMessage(_));
    let expected_root = canonical_batch_commitment(entries, is_common);
    let t0 = Instant::now();
    let seal = prove(backend)?;
    let prove_s = t0.elapsed().as_secs_f64();

    let tv = Instant::now();
    let (m, st) = verify_pq_seal(engine.catalog(), &engine.seal_key(), &seal.bytes)
        .map_err(|e| format!("verify failed: {e}"))?;
    let verify_ms = tv.elapsed().as_secs_f64() * 1e3;

    if st.sig_count != entries.len() as u32
        || st.batch_commitment != expected_root
        || st.common_msg_flag != case_mode.flag()
        || st.common_msg_digest != case_mode.digest()
    {
        return Err("verified PqStatement does not match expected batch inputs".to_owned());
    }
    println!(
        "[{label}] {scheme_label} x{} ({m:?}, leaf_cap={cap}, {}): prove={prove_s:.3}s ({:.1} sigs/s), seal={} B, verify={verify_ms:.2}ms",
        entries.len(),
        if is_common { "Common" } else { "Multi" },
        entries.len() as f64 / prove_s,
        seal.bytes.len(),
    );
    Ok(())
}

fn run_xmss_case<B: PqBackend + Sync>(
    engine: &PqEngine,
    backend: &B,
    label: &str,
    batch: &[XmssSignedMessage],
    case_mode: BatchMode,
    proof_mode: ProofMode,
    cap: usize,
) -> Result<(), String> {
    let entries: Vec<BatchEntry> = batch.iter().map(XmssSignedMessage::entry).collect();
    run_and_verify(engine, backend, label, "XMSS-128", &entries, case_mode, cap, |b| {
        match proof_mode {
            ProofMode::Auto => engine.prove_xmss_auto(batch, case_mode, b),
            ProofMode::Recursive => engine.prove_xmss_recursive(batch, case_mode, cap, b),
            ProofMode::Direct => engine.prove_xmss_direct(batch, case_mode, b),
        }
    })
}

fn run_slh_case<B: PqBackend + Sync>(
    engine: &PqEngine,
    backend: &B,
    label: &str,
    batch: &[SlhDsaSignedMessage],
    case_mode: BatchMode,
    proof_mode: ProofMode,
    cap: usize,
) -> Result<(), String> {
    let entries: Vec<BatchEntry> = batch.iter().map(SlhDsaSignedMessage::entry).collect();
    run_and_verify(engine, backend, label, "SLH-DSA-128s", &entries, case_mode, cap, |b| {
        match proof_mode {
            ProofMode::Auto => engine.prove_slh_dsa_auto(batch, case_mode, b),
            ProofMode::Recursive => engine.prove_slh_dsa_recursive(batch, case_mode, cap, b),
            ProofMode::Direct => engine.prove_slh_dsa_direct(batch, case_mode, b),
        }
    })
}

fn execute_bench<B: PqBackend + Sync>(
    cfg: &CliConfig,
    scheme: Scheme,
    engine: &PqEngine,
    backend: &B,
) -> Result<(), String> {
    let leaf_cap = cfg.leaf_cap.unwrap_or(match scheme {
        Scheme::SlhDsa128s => PqEngine::DEFAULT_SLH_LEAF_CAP,
        Scheme::Xmss128 { .. } => PqEngine::DEFAULT_XMSS_LEAF_CAP,
    });
    let batch_mode =
        if cfg.common_msg { BatchMode::CommonMessage([0xAB; 32]) } else { BatchMode::MultiMessage };
    let common_opt = match batch_mode {
        BatchMode::MultiMessage => None,
        BatchMode::CommonMessage(m) => Some(m),
    };

    if cfg.matrix {
        let common_digest = [0xAB; 32];
        match scheme {
            Scheme::Xmss128 { height } => {
                let t_gen = Instant::now();
                let multi65k = make_xmss_batch(height, 65_536, None);
                let common32k = make_xmss_batch(height, 32_768, Some(common_digest));
                println!(
                    "Generated 65,536 Multi + 32,768 Common XMSS sigs in {:.2}s",
                    t_gen.elapsed().as_secs_f64()
                );

                run_xmss_case(
                    engine,
                    backend,
                    "warmup-direct",
                    &multi65k[..1024],
                    BatchMode::MultiMessage,
                    ProofMode::Direct,
                    1024,
                )?;
                run_xmss_case(
                    engine,
                    backend,
                    "warmup-rec",
                    &multi65k[..8192],
                    BatchMode::MultiMessage,
                    ProofMode::Recursive,
                    8192,
                )?;

                run_xmss_case(
                    engine,
                    backend,
                    "formal",
                    &multi65k[..1024],
                    BatchMode::MultiMessage,
                    ProofMode::Direct,
                    1024,
                )?;
                run_xmss_case(
                    engine,
                    backend,
                    "formal",
                    &multi65k[..5000],
                    BatchMode::MultiMessage,
                    ProofMode::Recursive,
                    4096,
                )?;
                run_xmss_case(
                    engine,
                    backend,
                    "formal",
                    &multi65k[..5000],
                    BatchMode::MultiMessage,
                    ProofMode::Recursive,
                    8192,
                )?;
                run_xmss_case(
                    engine,
                    backend,
                    "formal",
                    &multi65k[..8192],
                    BatchMode::MultiMessage,
                    ProofMode::Recursive,
                    4096,
                )?;
                run_xmss_case(
                    engine,
                    backend,
                    "formal",
                    &multi65k[..8192],
                    BatchMode::MultiMessage,
                    ProofMode::Recursive,
                    8192,
                )?;
                run_xmss_case(
                    engine,
                    backend,
                    "formal",
                    &multi65k[..16384],
                    BatchMode::MultiMessage,
                    ProofMode::Recursive,
                    4096,
                )?;
                run_xmss_case(
                    engine,
                    backend,
                    "formal",
                    &multi65k[..16384],
                    BatchMode::MultiMessage,
                    ProofMode::Recursive,
                    8192,
                )?;
                run_xmss_case(
                    engine,
                    backend,
                    "formal",
                    &multi65k[..32768],
                    BatchMode::MultiMessage,
                    ProofMode::Recursive,
                    8192,
                )?;
                run_xmss_case(
                    engine,
                    backend,
                    "formal",
                    &multi65k[..65536],
                    BatchMode::MultiMessage,
                    ProofMode::Recursive,
                    8192,
                )?;
                run_xmss_case(
                    engine,
                    backend,
                    "formal",
                    &common32k[..32768],
                    BatchMode::CommonMessage(common_digest),
                    ProofMode::Recursive,
                    8192,
                )?;
            }
            Scheme::SlhDsa128s => {
                let t_gen = Instant::now();
                let multi4k = make_slh_batch(4096, None);
                let common4k = make_slh_batch(4096, Some(common_digest));
                println!(
                    "Generated 4,096 Multi + 4,096 Common SLH-DSA sigs in {:.2}s",
                    t_gen.elapsed().as_secs_f64()
                );

                run_slh_case(
                    engine,
                    backend,
                    "warmup-direct",
                    &multi4k[..160],
                    BatchMode::MultiMessage,
                    ProofMode::Direct,
                    160,
                )?;
                run_slh_case(
                    engine,
                    backend,
                    "warmup-rec",
                    &multi4k[..1024],
                    BatchMode::MultiMessage,
                    ProofMode::Recursive,
                    1024,
                )?;

                run_slh_case(
                    engine,
                    backend,
                    "formal",
                    &multi4k[..160],
                    BatchMode::MultiMessage,
                    ProofMode::Direct,
                    160,
                )?;
                run_slh_case(
                    engine,
                    backend,
                    "formal",
                    &multi4k[..1024],
                    BatchMode::MultiMessage,
                    ProofMode::Recursive,
                    512,
                )?;
                run_slh_case(
                    engine,
                    backend,
                    "formal",
                    &multi4k[..1024],
                    BatchMode::MultiMessage,
                    ProofMode::Recursive,
                    1024,
                )?;
                run_slh_case(
                    engine,
                    backend,
                    "formal",
                    &multi4k[..2048],
                    BatchMode::MultiMessage,
                    ProofMode::Recursive,
                    512,
                )?;
                run_slh_case(
                    engine,
                    backend,
                    "formal",
                    &multi4k[..2048],
                    BatchMode::MultiMessage,
                    ProofMode::Recursive,
                    1024,
                )?;
                run_slh_case(
                    engine,
                    backend,
                    "formal",
                    &multi4k[..4096],
                    BatchMode::MultiMessage,
                    ProofMode::Recursive,
                    512,
                )?;
                run_slh_case(
                    engine,
                    backend,
                    "formal",
                    &multi4k[..4096],
                    BatchMode::MultiMessage,
                    ProofMode::Recursive,
                    1024,
                )?;
                run_slh_case(
                    engine,
                    backend,
                    "formal",
                    &common4k[..4096],
                    BatchMode::CommonMessage(common_digest),
                    ProofMode::Recursive,
                    1024,
                )?;
            }
        }
        return Ok(());
    }

    match scheme {
        Scheme::Xmss128 { height } => {
            let t_gen = Instant::now();
            let batch = make_xmss_batch(height, cfg.count, common_opt);
            println!(
                "Generated {} XMSS-128(h={height}) sigs in {:.2}s",
                cfg.count,
                t_gen.elapsed().as_secs_f64()
            );
            run_xmss_case(engine, backend, "warmup", &batch, batch_mode, cfg.proof_mode, leaf_cap)?;
            run_xmss_case(engine, backend, "formal", &batch, batch_mode, cfg.proof_mode, leaf_cap)?;
        }
        Scheme::SlhDsa128s => {
            let t_gen = Instant::now();
            let batch = make_slh_batch(cfg.count, common_opt);
            println!(
                "Generated {} SLH-DSA-128s sigs in {:.2}s",
                cfg.count,
                t_gen.elapsed().as_secs_f64()
            );
            run_slh_case(engine, backend, "warmup", &batch, batch_mode, cfg.proof_mode, leaf_cap)?;
            run_slh_case(engine, backend, "formal", &batch, batch_mode, cfg.proof_mode, leaf_cap)?;
        }
    }
    Ok(())
}

fn main() -> Result<(), String> {
    let cfg = parse_args()?;
    let scheme = match cfg.scheme_name.as_str() {
        "xmss" => Scheme::Xmss128 { height: 16 },
        "slh" => Scheme::SlhDsa128s,
        other => {
            return Err(format!("unknown scheme '{other}'; expected 'xmss' or 'slh'\n{USAGE}"))
        }
    };

    if !cfg.matrix {
        let total_comps = batch_compression_count(cfg.count, scheme);
        println!(
            "Config: scheme={}, count={}, proof_mode={:?}, batch_mode={}, WOTS+C(L={}, V={}), exact_comps={}, threads={}",
            scheme.name(),
            cfg.count,
            cfg.proof_mode,
            if cfg.common_msg { "CommonMessage" } else { "MultiMessage" },
            WOTS_LEN,
            WOTS_TARGET_STEPS,
            total_comps,
            rayon::current_num_threads(),
        );
    } else {
        println!(
            "Matrix Config: scheme={}, WOTS+C(L={}, V={}), threads={}",
            scheme.name(),
            WOTS_LEN,
            WOTS_TARGET_STEPS,
            rayon::current_num_threads(),
        );
    }

    let t_setup = Instant::now();
    let engine = PqEngine::setup(scheme, None)?;
    println!(
        "PqEngine setup for {} completed in {:.2}s",
        scheme.name(),
        t_setup.elapsed().as_secs_f64()
    );

    if cfg.use_cuda {
        #[cfg(feature = "cuda")]
        {
            let tc = Instant::now();
            let dev = engine.prepare_cuda_single(cfg.device_id, cfg.include_direct)?;
            println!(
                "CUDA single-GPU prepare (dev={}, include_direct={}) completed in {:.2}s",
                cfg.device_id,
                cfg.include_direct,
                tc.elapsed().as_secs_f64()
            );
            execute_bench(&cfg, scheme, &engine, &dev)
        }
        #[cfg(not(feature = "cuda"))]
        {
            Err("--cuda requires building with `--features cuda`".to_owned())
        }
    } else {
        let cpu = cpu_backend();
        execute_bench(&cfg, scheme, &engine, &cpu)
    }
}

#[cfg(feature = "cuda")]
use std::{
    env, fs,
    path::{Path, PathBuf},
};

#[cfg(not(feature = "cuda"))]
fn main() {}

#[cfg(feature = "cuda")]
fn main() {
    if !cfg!(target_os = "linux") {
        panic!("cuda_kernels CUDA support requires Linux");
    }

    let manifest_dir =
        PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR is not set"));
    let cuda_dir = manifest_dir.join("cuda");
    let cuda_home = PathBuf::from(env::var("CUDA_HOME").expect("CUDA_HOME must be set"));
    let cuda_arch = env::var("CUDA_ARCH").unwrap_or_else(|_| "native".into());
    let cuda_include_dir = cuda_home.join("include");
    let cuda_lib_dir = cuda_home.join("lib64");
    let cuda_runtime_header = cuda_include_dir.join("cuda_runtime_api.h");

    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=ZKDTVM_BUILD_CUDA_TESTS");
    println!("cargo:rustc-check-cfg=cfg(zkdtvm_cuda_tests)");
    print_cuda_rerun_rules(&cuda_dir);

    let build_cuda_tests = env::var("ZKDTVM_BUILD_CUDA_TESTS").ok().as_deref() == Some("ON");
    let mut cmake_cfg = cmake::Config::new(cuda_dir);
    cmake_cfg.profile("Release");
    cmake_cfg.define("CMAKE_CUDA_COMPILER", cuda_home.join("bin/nvcc"));
    cmake_cfg.define("CMAKE_CUDA_ARCHITECTURES", cuda_arch);
    cmake_cfg.define("ZKDTVM_BUILD_CUDA_TESTS", if build_cuda_tests { "ON" } else { "OFF" });
    if build_cuda_tests {
        println!("cargo:rustc-cfg=zkdtvm_cuda_tests");
    }
    let generated = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR is not set"));
    generate_blake_layout(&generated);
    cmake_cfg.define("NATIVE_BLAKE_LAYOUT_DIR", generated);
    let dst = cmake_cfg.build();

    println!("cargo:rustc-link-search=native={}", dst.display());
    println!("cargo:rustc-link-search=native={}", cuda_lib_dir.display());
    println!("cargo:rustc-link-lib=static=zkdtvm-gpu");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=nvrtc");
    println!("cargo:rustc-link-lib=dylib=cuda");
    println!("cargo:rustc-link-lib=dylib=stdc++");

    generate_cuda_runtime_bindings(
        &cuda_runtime_header,
        &cuda_include_dir,
        &PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR is not set")).join("cuda_bindings.rs"),
    );
}

#[cfg(feature = "cuda")]
fn generate_blake_layout(out: &Path) {
    use blake3_air::{
        blake3::{
            chunk::ChunkCols,
            stream::BlockCols,
            tree::{MergeCols, Uint21},
            CompressionCols, SCHEDULE,
        },
        byte::{ByteGCols, SplitWord},
        canonical::CanonicalBytesCols,
        sampler::SampleCols,
        transcript::{TranscriptInputCols, TranscriptStateCols},
        IV,
    };
    use std::{
        fmt::Write,
        mem::{offset_of, size_of},
    };
    type C = CompressionCols<u8>;
    type G = ByteGCols<u8>;
    let mut header = String::from("#pragma once\n// Generated from the native Rust BLAKE3 AIR.\n");
    macro_rules! columns {
        ($prefix:literal, $ty:ty, $($col:ident),+ $(,)?) => {
            writeln!(header, "constexpr unsigned {}_width = {};", $prefix, size_of::<$ty>()).unwrap();
            $(writeln!(header, "constexpr unsigned {}_{} = {};", $prefix, stringify!($col), offset_of!($ty, $col)).unwrap();)+
        };
    }
    columns!(
        "c",
        C,
        cv_low,
        cv_high,
        message,
        counter,
        block_len,
        flags,
        rounds,
        output,
        multiplicity
    );
    columns!("g", G, a_mid, d_mid, c_mid, b_mid, a_out, d_out, c_out, b_out);
    columns!("split", SplitWord<u8>, xor, low);
    columns!(
        "BlockCols",
        BlockCols<u8>,
        scope,
        active,
        position,
        offset,
        end,
        length,
        group_used,
        tail_byte,
        message,
        cv,
        output
    );
    columns!(
        "ChunkCols",
        ChunkCols<u8>,
        block,
        counter,
        first,
        last,
        chunk_start,
        block_fifteen,
        chunk_end,
        multi,
        publish_cv,
        completion,
        short_root,
        first_inverse,
        last_inverse,
        start_inverse,
        fifteen_inverse,
        remaining,
        length_delta
    );
    columns!(
        "MergeCols",
        MergeCols<u8>,
        scope,
        active,
        root,
        length,
        start,
        exponent,
        split,
        left_slack,
        right_slack,
        end_slack,
        key,
        left,
        right,
        output
    );
    columns!("Uint21", Uint21<u8>, low, high);
    columns!("Canonical", CanonicalBytesCols<u8>, bytes, high_inverse);
    columns!(
        "Sample",
        SampleCols<u8>,
        raw,
        high7,
        high_inverse,
        low_inverse,
        raw_reject,
        is_field,
        reject,
        bits,
        byte_bits,
        masked,
        value
    );
    columns!(
        "TranscriptStateCols",
        TranscriptStateCols<u8>,
        sample,
        proof_idx,
        step,
        tidx,
        active,
        first,
        last,
        flush,
        flush_idx,
        observation_count,
        observation_inverse,
        pending_field,
        have_seed,
        lanes,
        seed,
        next_lane,
        next_have_seed,
        next_seed
    );
    columns!(
        "TranscriptInputCols",
        TranscriptInputCols<u8>,
        fields,
        offset,
        end,
        length,
        position,
        proof_idx,
        flush_idx,
        active,
        result,
        have_seed,
        seed_row,
        total_observations,
        processed,
        observe_start_tidx,
        observed,
        old_seed,
        before_h,
        after_h,
        first_message_limbs
    );
    writeln!(
        header,
        "constexpr unsigned transcript_purpose = {};",
        blake3_air::blake3::controllers::TRANSCRIPT_PURPOSE
    )
    .unwrap();
    writeln!(header, "__device__ __constant__ unsigned round_message[{}][16] = {{", SCHEDULE.len())
        .unwrap();
    for row in SCHEDULE {
        writeln!(header, "{},", format!("{row:?}").replace('[', "{").replace(']', "}")).unwrap();
    }
    writeln!(header, "}};").unwrap();
    writeln!(
        header,
        "__device__ __constant__ unsigned witness_iv[4] = {};",
        format!("{:?}", &IV[..4]).replace('[', "{").replace(']', "}")
    )
    .unwrap();
    fs::write(out.join("native_blake_layout.cuh"), header).expect("native BLAKE3 layout");
}

#[cfg(feature = "cuda")]
fn generate_cuda_runtime_bindings(header: &Path, cuda_include_dir: &Path, output: &Path) {
    let bindings = bindgen::Builder::default()
        .header(header.to_string_lossy())
        .clang_arg(format!("-I{}", cuda_include_dir.display()))
        .size_t_is_usize(true)
        .generate_comments(false)
        .layout_tests(true)
        .allowlist_type("cuda.*")
        .allowlist_type("CU.*")
        .allowlist_function("cuda.*")
        .allowlist_var("cuda.*")
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
        .generate()
        .expect("failed to generate CUDA runtime bindings");

    bindings.write_to_file(output).expect("failed to write CUDA bindings");
}

#[cfg(feature = "cuda")]
fn print_cuda_rerun_rules(dir: &Path) {
    println!("cargo:rerun-if-changed={}", dir.display());

    for entry in fs::read_dir(dir).expect("failed to read cuda source directory") {
        let entry = entry.expect("failed to read cuda source directory entry");
        let path = entry.path();

        if path.is_dir() {
            print_cuda_rerun_rules(&path);
            continue;
        }

        let file_name = path.file_name().and_then(|name| name.to_str());
        let extension = path.extension().and_then(|ext| ext.to_str());
        if file_name == Some("CMakeLists.txt") || matches!(extension, Some("cu" | "cuh")) {
            println!("cargo:rerun-if-changed={}", path.display());
        }
    }
}

//! Keep fixed operands in the window until ordered publication. Only operations
//! needing extra state build typed facts during the existing RAM count pass.
use crate::packing::calls::{flat, Aligned, Blake2f, Call};
use aot::window::WindowCounts;
use prover_core::engine::working_set::{Payload, WorkingSet};
use rv64::witness::AlignedRecord;
use rv64::{native_record::CapturedPermutation, syscalls::SyscallCode, witness::MemoryEffect};
use rv64_air::{
    hash::sha256,
    numeric::{self, jumpdest, keccak_controller, rlp, sponge, standard},
    precompiles::k1_recover,
};
use rv64_vm::rv64::{
    events::{Blake2fCapture, Cursor},
    Calls, Header,
};
use std::sync::Arc;

type Result<T> = std::result::Result<T, &'static str>;

#[derive(Default)]
pub(crate) struct Facts {
    decoded: Vec<(usize, Call)>,
    charge: Payload,
}

enum Source {
    Input,
    Copy,
    Store,
    Swap,
    Aligned,
    Decoded,
}

fn source(code: SyscallCode, imm: u16, [dst, src]: [u64; 2]) -> Source {
    use SyscallCode::*;
    match code {
        HALT | COMMIT | HINT_LEN | HINT_READ | PUBLIC_WRITE | DEBUG_WRITE | HINT_ORACLE => {
            Source::Input
        }
        MEMCPY_STREAM_IMM if imm == 31 && (dst | src) % 8 == 0 => Source::Copy,
        STORE_U32_ZEXT256 if imm == 0 => Source::Store,
        UINT256_SWAP if imm == 0 => Source::Swap,
        _ if abi::syscalls::Aligned256::from_code(code as u32).is_some() => Source::Aligned,
        _ => Source::Decoded,
    }
}

fn aligned(h: &Header, code: SyscallCode, cells: &[u64]) -> Result<Aligned> {
    let [dst, src] = h.args;
    let unary = code == SyscallCode::UINT256_IS_ZERO;
    let valid = |p| (32..=(1u64 << 48) - 32).contains(&p) && p % 32 == 0;
    if code == SyscallCode::UINT256_SWAP
        || h.selector >> 16 != 0
        || !valid(dst)
        || (unary && src != 0)
        || (!unary && (!valid(src) || src == dst))
        || cells.len() != if unary { 4 } else { 8 }
    {
        return Err("invalid aligned RV64 snapshot");
    }
    // Capture stores destination first. The packed writer expects source
    // limbs, a zero carry slot, then the original destination limbs.
    let mut words = [0; 17];
    let mut split = |start: usize, values: &[u64]| {
        for (pair, &cell) in words[start..].chunks_exact_mut(2).zip(values) {
            pair[0] = cell as u32;
            pair[1] = (cell >> 32) as u32;
        }
    };
    split(9, &cells[..4]);
    split(0, &cells[4..]);
    Ok(Aligned(AlignedRecord { dst, src, step: h.step, code: code as u32, words }))
}

impl Facts {
    pub(crate) fn project(
        calls: &Calls,
        counts: &mut WindowCounts,
        budget: &Option<Arc<WorkingSet>>,
    ) -> Result<Self> {
        let mut out = Self { charge: Payload::new(budget.clone()), ..Self::default() };
        let mut decoder = Decoder::default();
        let mut cursor = Cursor::default();
        let mut scratch = Vec::new();
        let mut scratch_credit = Payload::new(budget.clone());
        let mut heap = 0usize;
        for (index, h) in calls.headers.iter().enumerate() {
            let (code, imm) = SyscallCode::decode(h.selector.into()).ok_or("unknown RV64 call")?;
            let decode = matches!(source(code, imm, h.args), Source::Decoded);
            let collect = decode
                && !matches!(
                    code,
                    SyscallCode::JUMPDEST_SCAN
                        | SyscallCode::BLAKE2B_ROUNDS
                        | SyscallCode::UINT256_DIVREM
                        | SyscallCode::UINT256_ADDMOD
                        | SyscallCode::UINT256_MUL_LO
                )
                && abi::syscalls::Shift256::from_code(code as u32).is_none();
            let mut effects = 0usize;
            scratch.clear();
            cursor.visit(calls, h, |e| {
                let n = &mut counts.ram[e.bucket()];
                *n = n.checked_add(1).ok_or("RV64 bucket overflow")?;
                effects += 1;
                if collect {
                    if scratch.len() == scratch.capacity() {
                        let capacity = (scratch.len() + 1).max(4).next_power_of_two();
                        scratch_credit
                            .ensure(capacity * size_of::<MemoryEffect>())
                            .map_err(|_| "RV64 projection scratch budget")?;
                        scratch
                            .try_reserve_exact(capacity - scratch.len())
                            .map_err(|_| "RV64 projection scratch allocation")?;
                    }
                    scratch.push(e);
                }
                Ok(())
            })?;
            if !decode {
                decoder.cell = h.end;
                continue;
            }
            let cap = (out.decoded.len() + 1).max(4).next_power_of_two();
            // A stream writer can hold separate read and write vectors while
            // joining their effects. Fixed calls also carry boxed operands.
            let staging = effects
                .checked_mul(4 * size_of::<rv64_air::ram::CellEffect>())
                .and_then(|bytes| bytes.checked_add(4096))
                .ok_or("RV64 projection size")?;
            let bytes = heap
                .checked_add(cap * size_of::<(usize, Call)>())
                .and_then(|bytes| bytes.checked_add(staging))
                .ok_or("RV64 fact storage overflow")?;
            out.charge.ensure(bytes).map_err(|_| "RV64 projection storage")?;
            if out.decoded.len() == out.decoded.capacity() {
                out.decoded
                    .try_reserve_exact(cap - out.decoded.len())
                    .map_err(|_| "RV64 fact allocation")?;
            }
            let fact = decoder.decode(calls, h, code, imm, &scratch)?;
            if fact.owned_bytes() > staging {
                return Err("RV64 writer exceeded projection bound");
            }
            heap = heap.checked_add(fact.owned_bytes()).ok_or("RV64 fact storage overflow")?;
            out.decoded.push((index, fact));
        }
        cursor.finish(calls)?;
        if decoder.output != calls.outputs.len()
            || decoder.recovery != calls.recoveries.len()
            || decoder.extra != calls.extra.len()
            || decoder.cell != calls.cells.len()
        {
            return Err("unconsumed RV64 precompile inputs");
        }
        Ok(out)
    }

    pub(crate) fn publish<W: rv64::witness::DeviceWitness>(
        self,
        calls: &Calls,
        request: &mut super::Request<'_, W>,
        emit: &mut impl crate::packet::NativeSink<Witness = W>,
    ) -> std::result::Result<(), String> {
        let mut decoded = self.decoded.into_iter();
        let mut start = 0;
        for (index, h) in calls.headers.iter().enumerate() {
            let (code, imm) = SyscallCode::decode(h.selector.into()).ok_or("unknown RV64 call")?;
            let cells = calls.cells.get(start..h.end).ok_or("invalid RV64 call span")?;
            start = h.end;
            let [dst, src] = h.args;
            let fact = match source(code, imm, h.args) {
                Source::Input => continue,
                Source::Copy => Call::Copy32(numeric::CapturedCopy::new(h.step, dst, src, cells)?),
                Source::Store => Call::Store(numeric::CapturedCopy::new(h.step, dst, src, cells)?),
                Source::Swap => Call::Swap(numeric::CapturedCopy::new(h.step, dst, src, cells)?),
                Source::Aligned => Call::Aligned(aligned(h, code, cells)?),
                Source::Decoded => {
                    let (ordinal, fact) = decoded.next().ok_or("missing decoded RV64 call")?;
                    if ordinal != index {
                        return Err("RV64 call order mismatch".into());
                    }
                    fact
                }
            };
            for packet in request.pools.push(fact, |p, s| emit.admits_reader(p, &[s]))? {
                super::Request::computation(request.registry, request.started, packet, emit)?;
            }
        }
        if decoded.len() != 0 || start != calls.cells.len() {
            return Err("trailing RV64 call data".into());
        }
        Ok(())
    }
}

#[derive(Default)]
struct Decoder {
    cell: usize,
    output: usize,
    recovery: usize,
    extra: usize,
}

impl Decoder {
    fn result<'a>(&mut self, calls: &'a Calls, len: usize) -> Result<&'a [u32]> {
        let begin = self.output;
        self.output += len;
        calls.outputs.get(begin..self.output).ok_or("short RV64 arithmetic output")
    }

    fn decode(
        &mut self,
        calls: &Calls,
        h: &Header,
        code: SyscallCode,
        imm: u16,
        effects: &[MemoryEffect],
    ) -> Result<Call> {
        use SyscallCode::*;
        let step = h.step;
        let [dst, src] = h.args;
        let raw = calls.cells.get(self.cell..h.end).ok_or("invalid RV64 call span")?;
        self.cell = h.end;
        let mut missing = false;
        // The first observation of a cell is its pre-call value. The AIR writer
        // carries partial stores forward internally (e.g. two halves of one cell).
        let mut read = |address| {
            effects.iter().find(|e| e.address == address).map_or_else(
                || {
                    missing = true;
                    0
                },
                |e| e.before,
            )
        };
        let fact = match code {
            HALT | COMMIT | HINT_LEN | HINT_READ | PUBLIC_WRITE | DEBUG_WRITE | HINT_ORACLE => {
                return Err("input unexpectedly routed to precompile decoder");
            }
            KECCAK256_SHORT | KECCAK256_INIT | KECCAK256_MID | KECCAK256_FINAL => {
                let mut sessions = sponge::Sessions::default();
                let mut input = [0u64; 25];
                let mut start = 0;
                if matches!(code, KECCAK256_MID | KECCAK256_FINAL) {
                    input.copy_from_slice(&raw[2..27]);
                    sessions.insert(
                        dst,
                        (u32::try_from(raw[1]).map_err(|_| "invalid sponge predecessor")?, input),
                    );
                    start = 27;
                }
                let more = matches!(code, KECCAK256_INIT | KECCAK256_MID);
                let len = if more { 136 } else { usize::from(imm) };
                let offset = (src & 7) as usize;
                let n = if len == 0 { 0 } else { (offset + len).div_ceil(8) };
                for i in 0..len {
                    let b = (raw[start + (i + offset) / 8] >> (8 * ((i + offset) % 8))) & 255;
                    input[i / 8] ^= b << (8 * (i % 8));
                }
                if !more {
                    input[len / 8] ^= 1 << (8 * (len % 8));
                    input[16] ^= 1 << 63;
                }
                let output = raw[start + n..start + n + 25].try_into().unwrap();
                let saved = CapturedPermutation { input, output };
                Call::Sponge(Box::new(sponge::Call::from_capture(
                    step,
                    code,
                    imm,
                    dst,
                    src,
                    &mut sessions,
                    Some(saved),
                    &mut read,
                )?))
            }
            KECCAK_PERMUTE => {
                let n = 25 + usize::from(dst & 4 != 0);
                let input = std::array::from_fn(|i| {
                    if n == 25 {
                        raw[i]
                    } else {
                        (raw[i] >> 32) | (raw[i + 1] << 32)
                    }
                });
                let output = raw[n..n + 25].try_into().unwrap();
                Call::Keccak(Box::new(keccak_controller::Call::from_capture(
                    step,
                    dst,
                    src,
                    Some(CapturedPermutation { input, output }),
                    &mut read,
                )?))
            }
            SECP256K1_RECOVER => {
                let saved =
                    calls.recoveries.get(self.recovery).ok_or("missing recovered signature")?;
                self.recovery += 1;
                let captured = curves::weierstrass::secp256k1::recovery::CapturedRecovery {
                    input: saved.input,
                    odd: saved.odd,
                    result: saved.result.clone(),
                };
                Call::K1(Box::new(k1_recover::Call::from_capture(
                    step,
                    dst,
                    src,
                    imm,
                    Some(captured),
                    &mut read,
                )?))
            }
            JUMPDEST_SCAN => {
                // A bitmap can cover thousands of cells. Index its two contiguous
                // snapshots directly, including code/bitmap aliasing.
                let bitmap = raw[0] & !7;
                let code_len = ((dst & 4) as usize + raw[1] as usize).div_ceil(8);
                let address = dst & !7;
                let lookup = |at: u64| {
                    if at == src {
                        return raw[0];
                    }
                    if at == src + 8 {
                        return raw[1];
                    }
                    let i = (at.wrapping_sub(address) / 8) as usize;
                    if i < code_len {
                        raw[2 + i]
                    } else {
                        raw[2 + code_len + ((at - bitmap) / 8) as usize]
                    }
                };
                Call::Jump(jumpdest::Call::new(step, imm, dst, src, lookup)?)
            }
            RLP_BRANCH_SCAN => Call::Rlp(Box::new(rlp::Call::new(step, imm, dst, src, &mut read)?)),
            BLAKE2B_ROUNDS => {
                let capture = Blake2fCapture::decode(raw)?;
                Call::Blake2f(Blake2f(Box::new(numeric::blake2f::Call::from_capture(
                    step,
                    dst,
                    src,
                    *capture.state,
                    *capture.message,
                    *capture.result,
                )?)))
            }
            REVERSE_COPY32 => flat::reverse(h, imm, effects)?,
            MEMCPY_STREAM_IMM | MEMSET_ZERO => {
                Call::Memory(numeric::CopyCall::new(step, code, imm, dst, src, &mut read)?)
            }
            UINT256_DIVREM | UINT256_ADDMOD => {
                flat::division(h, code, imm, raw, self.result(calls, 16)?)?
            }
            SHA_EXTEND | SHA_COMPRESS => Call::Sha(sha256::Call::from_execution(
                step,
                code,
                imm,
                dst,
                src,
                Some(self.result(calls, if code == SHA_EXTEND { 48 } else { 8 })?),
                &mut read,
            )?),
            UINT256_MUL_LO => flat::multiply(h, raw)?,
            _ if abi::syscalls::Shift256::from_code(code as u32).is_some() => flat::shift(h, raw)?,
            _ => {
                let len = match code {
                    U256XU2048_MUL => 72,
                    UINT256_MUL | BN254_FP_ADD | BN254_FP_SUB | BN254_FP_MUL => 8,
                    BN254_FP2_ADD | BN254_FP2_SUB | BN254_FP2_MUL | SECP256K1_ADD
                    | SECP256R1_ADD | BN254_ADD | SECP256K1_DOUBLE | SECP256R1_DOUBLE
                    | BN254_DOUBLE => 16,
                    BLS12381_ADD | BLS12381_DOUBLE | BLS12381_FP2_ADD | BLS12381_FP2_SUB
                    | BLS12381_FP2_MUL => 24,
                    BLS12381_FP_ADD | BLS12381_FP_SUB | BLS12381_FP_MUL => 12,
                    _ => return Err("unsupported RV64 numerical selector"),
                };
                let extra = if code == U256XU2048_MUL {
                    self.extra += 1;
                    Some(calls.extra[self.extra - 1])
                } else {
                    None
                };
                Call::Arithmetic(standard::Call::from_execution(
                    step,
                    code,
                    imm,
                    dst,
                    src,
                    extra,
                    self.result(calls, len)?,
                    &mut read,
                )?)
            }
        };
        if missing {
            return Err("RV64 call opened an uncaptured cell");
        }
        Ok(fact)
    }
}

#[test]
fn projection_credit_follows_the_window() {
    let snapshot = |chunks: usize| {
        // Unaligned code occupies one extra cell. Each bitmap cell holds
        // two consecutive outputs, captured once before the first write.
        let mut cells = vec![0x20_0000, (chunks * 32) as u64];
        cells.resize(2 + 4 * chunks + 1 + chunks.div_ceil(2), 0);
        let header = Header {
            step: 1,
            selector: SyscallCode::JUMPDEST_SCAN as u32,
            args: [0x104, 0x40],
            end: cells.len(),
        };
        Calls { cells, headers: vec![header], ..Default::default() }
    };
    let budget = WorkingSet::new(1 << 20);
    let project = |chunks| {
        Facts::project(&snapshot(chunks), &mut WindowCounts::default(), &Some(budget.clone()))
    };
    assert!(matches!(project(4096), Err("RV64 projection storage")));
    assert_eq!(budget.snapshot().0, 0);
    let first = project(2).unwrap();
    std::thread::scope(|scope| {
        scope
            .spawn(|| assert!(matches!(project(2), Err("RV64 projection storage"))))
            .join()
            .unwrap();
    });
    drop(first);
    drop(project(2).unwrap());
    assert_eq!(budget.snapshot().0, 0);
}

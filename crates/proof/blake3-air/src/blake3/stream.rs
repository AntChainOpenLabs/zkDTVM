//! Byte streams for fixed encoders and preparation layouts. Merkle and FS embed
//! the shared chunk certificate directly in their own data rows instead.
use super::{
    chunk::{self, ChunkCols},
    tree::{Buses, Scope},
    CompressionInput, PAYLOAD_FIELDS,
};
use crate::canonical::{eval_canonical_bytes, precompute_canonical_bytes, CanonicalBytesCols};
use core::{borrow::Borrow, mem::size_of};
use derive::AlignedBorrow;
use p3_air::BaseAir;
use p3_field::{AbstractField, Field, PrimeField32};
use p3_matrix::Matrix;
use prover_core::{
    ir::air::{NativeAir, NativeAirBuilder, RowColumn},
    protocol::blake3::{self as native, Purpose},
};

#[derive(Clone, Copy, Debug)]
pub struct StreamBuses {
    pub hash: Buses,
    pub block: u32,
    pub chain: u32,
    pub reset: u32,
}
#[repr(C)]
#[derive(AlignedBorrow, Clone, Debug)]
pub struct BlockCols<T> {
    pub scope: Scope<T>,
    pub active: T,
    pub position: ChunkCols<T>,
    pub offset: CanonicalBytesCols<T>,
    pub end: CanonicalBytesCols<T>,
    pub length: CanonicalBytesCols<T>,
    pub group_used: [T; 8],
    pub tail_byte: [T; 8],
    pub message: [T; 64],
    pub cv: [T; 16],
    pub output: [T; 16],
}
pub const BLOCK_WIDTH: usize = size_of::<BlockCols<u8>>();
pub const BLOCK_LOOKUPS: usize = 12 + 64 + chunk::POSITION_LOOKUPS + 10;

impl<T: AbstractField> BlockCols<T> {
    pub fn used(&self) -> T {
        T::from_canonical_u8(8) * self.group_used[1..].iter().cloned().sum::<T>()
            + self.tail_byte.iter().cloned().sum::<T>()
    }
    fn message(&self) -> [T; 32] {
        core::array::from_fn(|i| {
            self.message[2 * i].clone()
                + self.message[2 * i + 1].clone() * T::from_canonical_u16(256)
        })
    }
    pub fn block_payload(&self) -> Vec<T> {
        self.scope
            .iter()
            .cloned()
            .chain([self.length.value(), self.offset.value(), self.used()])
            .chain(self.message())
            .collect()
    }
    pub fn result_payload(&self) -> Vec<T> {
        self.scope
            .iter()
            .cloned()
            .chain([self.length.value()])
            .chain(self.output.iter().cloned())
            .collect()
    }
    fn chain(&self, after: bool, cv: bool) -> Vec<T> {
        let mut v: Vec<_> = self
            .scope
            .iter()
            .cloned()
            .chain([
                self.length.value(),
                if after { self.end.value() } else { self.offset.value() },
            ])
            .collect();
        if cv {
            v.extend(if after { self.output.clone() } else { self.cv.clone() });
        }
        v
    }
    fn compression(&self) -> Vec<T> {
        self.cv
            .iter()
            .cloned()
            .chain(self.message())
            .chain(self.position.counter_limbs())
            .chain([self.used(), self.position.flags(self.active.clone())])
            .chain(self.output.iter().cloned())
            .collect()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct BlockAir {
    pub buses: StreamBuses,
}
impl<F: Field> BaseAir<F> for BlockAir {
    fn width(&self) -> usize {
        BLOCK_WIDTH
    }
}
impl<AB: NativeAirBuilder> NativeAir<AB> for BlockAir
where
    AB::F: PrimeField32,
{
    fn width(&self) -> usize {
        BLOCK_WIDTH
    }
    fn num_public_values(&self) -> usize {
        0
    }
    fn required_max_beta_power(&self) -> usize {
        PAYLOAD_FIELDS + 1
    }
    fn build(&self, b: &mut AB) {
        {
            let q: &BlockCols<AB::VarMaybeExt> = b.main().borrow();
            let q = q.clone();
            let buses = self.buses.hash;
            for value in [&q.offset, &q.end, &q.length] {
                precompute_canonical_bytes(b, &value.bytes, buses.xor);
            }
            for byte in &q.message {
                buses.xor.retain(b, 0, &[byte.clone(), AB::zero_maybe(), byte.clone()]);
            }
            chunk::precompute(b, &q.position, buses.xor);
            for (schema, payload) in [
                (buses.compression, q.compression()),
                (
                    buses.context,
                    core::iter::once(q.scope[1].clone()).chain(q.cv.iter().cloned()).collect(),
                ),
                (self.buses.chain, q.chain(false, true)),
                (self.buses.chain, q.chain(true, true)),
                (self.buses.reset, q.chain(false, false)),
                (self.buses.reset, q.chain(true, false)),
                (self.buses.block, q.block_payload()),
                (
                    buses.cv,
                    q.scope
                        .iter()
                        .cloned()
                        .chain([q.position.chunk(), AB::one_maybe()])
                        .chain(q.output.iter().cloned())
                        .collect(),
                ),
                (
                    buses.completion,
                    q.scope
                        .iter()
                        .cloned()
                        .chain([q.length.value(), q.position.chunk() + AB::one_maybe()])
                        .collect(),
                ),
                (buses.result, q.result_payload()),
            ] {
                let d = buses.denominator(b, schema, payload);
                b.retain_precomputed(d);
            }
        }
        {
            let reserved = b.project_columns((0..BLOCK_WIDTH).map(RowColumn::Main));
            let row = reserved.row_slice(0);
            let q: &BlockCols<AB::VarMaybeExt> = row.as_ref().borrow();
            if b.uses_request_byte() {
                for _ in 0..BLOCK_LOOKUPS - 10 {
                    b.send(AB::one_maybe());
                }
            } else {
                for _ in 0..BLOCK_LOOKUPS - 10 {
                    b.recv(AB::one_maybe());
                }
            }
            b.recv(q.active.clone());
            b.recv(q.position.chunk_start.clone());
            b.recv(q.active.clone() - q.position.chunk_start.clone());
            b.send(q.active.clone() - q.position.chunk_end.clone());
            b.recv(q.position.chunk_start.clone() - q.position.first.clone());
            b.send(q.position.chunk_end.clone() - q.position.last.clone());
            b.recv(q.active.clone());
            b.send(q.position.publish_cv.clone());
            b.send(q.position.completion.clone());
            b.send(q.position.short_root.clone());
        }
        {
            let reserved = b.project_columns((0..BLOCK_WIDTH).map(RowColumn::Main));
            let row = reserved.row_slice(0);
            let q: &BlockCols<AB::VarMaybeExt> = row.as_ref().borrow();
            let one = AB::one_maybe();
            b.assert_zero(q.active.clone() * (q.active.clone() - one.clone()));
            for value in [&q.offset, &q.end, &q.length] {
                eval_canonical_bytes(b, &value.bytes, value.high_inverse.clone());
            }
            for prefix in [&q.group_used, &q.tail_byte] {
                for flag in prefix {
                    b.assert_zero(flag.clone() * (flag.clone() - one.clone()));
                }
                for pair in prefix.windows(2) {
                    b.assert_zero(pair[1].clone() * (one.clone() - pair[0].clone()));
                }
            }
            b.assert_eq(q.tail_byte[0].clone(), q.group_used[0].clone());
            b.assert_zero(q.group_used[0].clone() * (one.clone() - q.active.clone()));
            for (group, bytes) in q.message.chunks_exact(8).enumerate() {
                let full = q.group_used.get(group + 1).cloned().unwrap_or_else(AB::zero_maybe);
                let tail = q.group_used[group].clone() - full.clone();
                for (index, byte) in bytes.iter().enumerate() {
                    let used = full.clone() + tail.clone() * q.tail_byte[index].clone();
                    b.assert_zero((one.clone() - used) * byte.clone());
                }
            }
            chunk::eval(
                b,
                &q.position,
                q.active.clone(),
                &q.offset,
                &q.end,
                &q.length,
                q.used(),
                q.group_used[0].clone(),
            );
        }
    }
}

impl<F: PrimeField32> BlockCols<F> {
    pub fn populate(
        &mut self,
        scope: Scope<F>,
        length: u32,
        offset: u32,
        input: &CompressionInput,
        output: [u32; 8],
    ) {
        self.scope = scope;
        self.active = F::one();
        let end = offset + u32::from(input.block_len);
        self.position.populate(offset, end, length);
        self.offset.populate(F::from_canonical_u32(offset));
        self.end.populate(F::from_canonical_u32(end));
        self.length.populate(F::from_canonical_u32(length));
        let used = usize::from(input.block_len);
        let groups = used.div_ceil(8);
        let tail = used - 8 * groups.saturating_sub(1);
        self.group_used = core::array::from_fn(|i| F::from_bool(i < groups));
        self.tail_byte = core::array::from_fn(|i| F::from_bool(i < tail));
        self.message =
            core::array::from_fn(|i| F::from_canonical_u8(input.block[i / 4].to_le_bytes()[i % 4]));
        let limbs = |words: [u32; 8]| {
            core::array::from_fn(|i| F::from_canonical_u16((words[i / 2] >> (16 * (i % 2))) as u16))
        };
        self.cv = limbs(input.cv);
        self.output = limbs(output);
    }
}

/// Native source traversal emits complete tuples and canonical intervals in one
/// pass. The receiver records only the data rows its source actually needs.
#[derive(Clone, Copy, Debug)]
pub enum Event {
    Data { offset: u32, input: CompressionInput, output: [u32; 8] },
    Merge { start: u32, count: u32, root: bool, input: CompressionInput, output: [u32; 8] },
}
fn data_input(
    cv: [u32; 8],
    counter: u32,
    block: &[u8; 64],
    block_len: u8,
    first: bool,
    last: bool,
    root: bool,
) -> CompressionInput {
    CompressionInput {
        cv,
        block: core::array::from_fn(|j| {
            u32::from_le_bytes(block[4 * j..4 * j + 4].try_into().unwrap())
        }),
        counter,
        block_len,
        flags: 64 | u8::from(first) | (u8::from(last) << 1) | (u8::from(root && last) << 3),
    }
}

/// The queue already has the digest. Only the compression tuple is needed.
pub fn queue_input(message: &[u8; 44]) -> CompressionInput {
    let mut block = [0; 64];
    block[..message.len()].copy_from_slice(message);
    data_input(Purpose::HintQueue.key_words(), 0, &block, message.len() as u8, true, true, true)
}

pub fn visit_message(purpose: Purpose, message: &[u8], mut event: impl FnMut(Event)) -> [u8; 32] {
    fn visit(
        purpose: Purpose,
        message: &[u8],
        start: u32,
        root: bool,
        event: &mut impl FnMut(Event),
    ) -> [u32; 8] {
        let geometry = native::Geometry::new(message.len());
        if geometry.chunks == 1 {
            let mut cv = purpose.key_words();
            for i in 0..geometry.data_blocks {
                let begin = i * 64;
                let end = (begin + 64).min(message.len());
                let mut block = [0; 64];
                block[..end - begin].copy_from_slice(&message[begin..end]);
                let last = i + 1 == geometry.data_blocks;
                let input = data_input(cv, start, &block, (end - begin) as u8, i == 0, last, root);
                cv = native::compress(cv, &block, input.block_len, u64::from(start), input.flags);
                event(Event::Data { offset: start * 1024 + begin as u32, input, output: cv });
            }
            cv
        } else {
            let split = native::left_chunks(geometry.chunks);
            let left = visit(purpose, &message[..split * 1024], start, false, event);
            let right =
                visit(purpose, &message[split * 1024..], start + split as u32, false, event);
            let mut block = [0; 64];
            block[..32].copy_from_slice(&native::bytes(left));
            block[32..].copy_from_slice(&native::bytes(right));
            let input = CompressionInput {
                cv: purpose.key_words(),
                block: core::array::from_fn(|j| {
                    u32::from_le_bytes(block[4 * j..4 * j + 4].try_into().unwrap())
                }),
                counter: 0,
                block_len: 64,
                flags: 68 | if root { 8 } else { 0 },
            };
            let output = native::compress(input.cv, &block, 64, 0, input.flags);
            event(Event::Merge { start, count: geometry.chunks as u32, root, input, output });
            output
        }
    }
    assert!(
        message.len() < <prover_core::KoalaBear as PrimeField32>::ORDER_U32 as usize,
        "recursive hash source exceeds canonical length"
    );
    native::bytes(visit(purpose, message, 0, true, &mut event))
}

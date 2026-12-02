//! The only adapter to BLAKE3 1.8.5's unstable platform API.
//! SIMD lanes are independent messages at the same absolute chunk index.
use crate::protocol::blake3::*;
use ::blake3::{platform::Platform, IncrementCounter};

/// Standard compression, including the native u64 counter domain. The recursive
/// AIR constrains its narrower counter domain at the authenticated source.
pub fn compress(cv: [u32; 8], block: &[u8; 64], len: u8, counter: u64, flags: u8) -> [u32; 8] {
    let mut cv = cv;
    Platform::detect().compress_in_place(&mut cv, block, len, counter, flags);
    cv
}

fn full_blocks<const BYTES: usize, const N: usize>(
    platform: Platform,
    key: &[u32; 8],
    inputs: [&[u8]; N],
    counter: u64,
    flags: u8,
    start: u8,
    end: u8,
) -> [[u8; 32]; N] {
    let inputs: [&[u8; BYTES]; N] = inputs.map(|input| input[..BYTES].try_into().unwrap());
    let mut output = [[0; 32]; N];
    platform.hash_many(
        &inputs,
        key,
        counter,
        IncrementCounter::No,
        flags,
        start,
        end,
        output.as_flattened_mut(),
    );
    output
}

fn chunk<const N: usize>(
    platform: Platform,
    key: &[u32; 8],
    inputs: [&[u8]; N],
    len: usize,
    counter: u64,
    root: bool,
) -> [[u8; 32]; N] {
    let end = CHUNK_END | if root { ROOT } else { 0 };
    let full = len / BLOCK_BYTES;
    let partial = len % BLOCK_BYTES;
    let final_flags = if partial == 0 { end } else { 0 };
    macro_rules! prefix {
        ($bytes:expr) => {
            full_blocks::<$bytes, N>(
                platform,
                key,
                inputs,
                counter,
                DERIVE_KEY_MATERIAL,
                CHUNK_START,
                final_flags,
            )
        };
    }
    // hash_many requires a compile-time whole-block size and has no true-length
    // argument. Only the partial tail is evaluated separately, never padded as
    // a full 64-byte message.
    let mut cvs = match full {
        0 => [bytes(*key); N],
        1 => prefix!(64),
        2 => prefix!(128),
        3 => prefix!(192),
        4 => prefix!(256),
        5 => prefix!(320),
        6 => prefix!(384),
        7 => prefix!(448),
        8 => prefix!(512),
        9 => prefix!(576),
        10 => prefix!(640),
        11 => prefix!(704),
        12 => prefix!(768),
        13 => prefix!(832),
        14 => prefix!(896),
        15 => prefix!(960),
        16 => prefix!(1024),
        _ => unreachable!("one chunk exceeds 1024 bytes"),
    };
    if partial != 0 || len == 0 {
        for (cv, input) in cvs.iter_mut().zip(inputs) {
            let mut tail = [0; BLOCK_BYTES];
            tail[..partial].copy_from_slice(&input[full * BLOCK_BYTES..]);
            let mut value = words(cv);
            platform.compress_in_place(
                &mut value,
                &tail,
                partial as u8,
                counter,
                DERIVE_KEY_MATERIAL | end | if full == 0 { CHUNK_START } else { 0 },
            );
            *cv = bytes(value);
        }
    }
    cvs
}

fn parent<const N: usize>(
    platform: Platform,
    key: &[u32; 8],
    left: [[u8; 32]; N],
    right: [[u8; 32]; N],
    root: bool,
) -> [[u8; 32]; N] {
    let blocks: [[u8; 64]; N] = core::array::from_fn(|lane| {
        let mut block = [0; 64];
        block[..32].copy_from_slice(&left[lane]);
        block[32..].copy_from_slice(&right[lane]);
        block
    });
    full_blocks::<64, N>(
        platform,
        key,
        blocks.each_ref().map(|b| b.as_slice()),
        0,
        DERIVE_KEY_MATERIAL | PARENT,
        0,
        if root { ROOT } else { 0 },
    )
}

struct Frontier<const N: usize> {
    platform: Platform,
    key: [u32; 8],
    counter: u64,
    left: Vec<[[u8; 32]; N]>,
}
impl<const N: usize> Frontier<N> {
    fn new(purpose: Purpose) -> Self {
        Self {
            platform: Platform::detect(),
            key: purpose.key_words(),
            counter: 0,
            left: Vec::new(),
        }
    }
    fn push(&mut self, inputs: [&[u8]; N], len: usize, last: bool) -> [[u8; 32]; N] {
        let mut cv =
            chunk(self.platform, &self.key, inputs, len, self.counter, self.counter == 0 && last);
        self.counter += 1;
        if last {
            while let Some(left) = self.left.pop() {
                cv = parent(self.platform, &self.key, left, cv, self.left.is_empty());
            }
        } else {
            // The final chunk is never eagerly merged without ROOT. Stack
            // entries are completed left subtrees, bounded by message geometry.
            let mut count = self.counter;
            while count & 1 == 0 {
                cv = parent(self.platform, &self.key, self.left.pop().unwrap(), cv, false);
                count >>= 1;
            }
            self.left.push(cv);
        }
        cv
    }
}

/// Equal-length rows retain SIMD across full prefixes, chunks and parents.
/// Irregular independent messages use the official incremental implementation.
pub fn hash_messages<const N: usize>(purpose: Purpose, inputs: [&[u8]; N]) -> [[u8; 32]; N] {
    if N == 0 {
        return [[0; 32]; N];
    }
    let len = inputs[0].len();
    if inputs.iter().any(|input| input.len() != len) {
        return inputs.map(|input| purpose.hash(input));
    }
    let mut frontier = Frontier::new(purpose);
    let chunks = Geometry::new(len).chunks;
    let mut output = [[0; 32]; N];
    for i in 0..chunks {
        let start = i * CHUNK_BYTES;
        let end = (start + CHUNK_BYTES).min(len);
        output =
            frontier.push(inputs.map(|input| &input[start..end]), end - start, i + 1 == chunks);
    }
    output
}

/// Bounded transposed PCS input. All but the last item contain a full chunk;
/// an empty row may be represented by an empty iterator or one zero-length item.
pub fn hash_chunks<const N: usize>(
    purpose: Purpose,
    chunks: impl Iterator<Item = ([[u8; CHUNK_BYTES]; N], usize)>,
) -> [[u8; 32]; N] {
    let mut chunks = chunks.peekable();
    let mut frontier = Frontier::new(purpose);
    let mut output = None;
    while let Some((data, len)) = chunks.next() {
        let last = chunks.peek().is_none();
        debug_assert!(len <= CHUNK_BYTES && (last || len == CHUNK_BYTES));
        output = Some(frontier.push(data.each_ref().map(|b| &b[..len]), len, last));
    }
    output.unwrap_or_else(|| frontier.push([&[]; N], 0, true))
}

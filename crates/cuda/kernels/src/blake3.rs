//! Standard derive-key BLAKE3 on bounded column-major row streams.
use crate::cudart::{
    allocation::DeviceAllocation,
    binding::{cudaError_t, cudaStream_t},
    error::{cuda_check, CudaResult},
    memory_pool::CudaMemPool,
    stream::CudaStream,
};
use prover_core::protocol::blake3::{
    compress, Geometry, Purpose, BLOCK_BYTES, CHUNK_BYTES, CHUNK_END, CHUNK_START,
    DERIVE_KEY_MATERIAL, PARENT,
};
use std::{ffi::c_void, sync::Arc};

pub const DIGEST_ELEMS: usize = 8;

/// Maximum leaf width in field words for the 0 B global-state single-tile fast path
/// (<= 16 BLAKE3 chunks = <= 4 frontier levels).
pub const SINGLE_TILE_MAX_WORDS: u64 = 4096;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Key(pub [u32; 8]);

#[repr(C)]
struct Prefix {
    cv: [u32; 8],
    block: [u32; 16],
    offset: u64,
    used: u32,
    reserved: u32,
}
const _: () = assert!(std::mem::size_of::<Prefix>() == 112);

extern "C" {
    fn blake3_cpu_full(
        chaining: *mut u32,
        tile: *const c_void,
        digests: *mut u32,
        first: u32,
        width: u32,
        total: u32,
        stride: u32,
        key: Key,
        fold_bottom: bool,
        node_key: Key,
        stream: cudaStream_t,
    ) -> cudaError_t;
    fn blake3_absorb_rows_single_tile(
        tile: *const c_void,
        digests: *mut u32,
        log_n: u32,
        width: u32,
        stride: u32,
        key: Key,
        fold_bottom: bool,
        node_key: Key,
        stream: cudaStream_t,
    ) -> cudaError_t;
    fn blake3_absorb_rows(
        chaining: *mut u32,
        pending: *mut u32,
        frontier: *mut u32,
        words: u64,
        tile: *const c_void,
        digests: *mut u32,
        log_n: u32,
        width: u32,
        stride: u32,
        total: u64,
        key: Key,
        fold_bottom: bool,
        node_key: Key,
        stream: cudaStream_t,
    ) -> cudaError_t;
    fn blake3_nodes(
        hashes: *mut u32,
        stride: u32,
        log_next: u32,
        levels: u32,
        inject: bool,
        key: Key,
        stream: cudaStream_t,
    ) -> cudaError_t;
    fn blake3_pow_launch(
        state: *const Prefix,
        frontier: *const u32,
        start: u32,
        count: u32,
        bits: u32,
        blocks: u32,
        key: Key,
        result: *mut u32,
        stream: cudaStream_t,
    ) -> cudaError_t;
}

impl Prefix {
    fn new(bytes: &[u8], key: Key) -> (Self, Vec<[u32; 8]>) {
        let mut frontier = vec![[0u32; 8]; Geometry::new(bytes.len() + 4).frontier_levels()];
        let mut cv = key.0;
        let mut blocks = bytes.chunks_exact(BLOCK_BYTES);
        for (index, block) in blocks.by_ref().enumerate() {
            let offset = index * BLOCK_BYTES;
            let end = offset + BLOCK_BYTES;
            let chunk_end = end % CHUNK_BYTES == 0;
            let mut flags = DERIVE_KEY_MATERIAL;
            if offset % CHUNK_BYTES == 0 {
                flags |= CHUNK_START;
            }
            if chunk_end {
                flags |= CHUNK_END;
            }
            cv = compress(cv, block.try_into().unwrap(), 64, (offset / CHUNK_BYTES) as u64, flags);
            if chunk_end {
                let chunks = end / CHUNK_BYTES;
                let level = chunks.trailing_zeros() as usize;
                for left in &frontier[..level] {
                    let mut pair = [0; BLOCK_BYTES];
                    for (slot, word) in pair.chunks_exact_mut(4).zip(left.iter().chain(&cv)) {
                        slot.copy_from_slice(&word.to_le_bytes());
                    }
                    cv = compress(key.0, &pair, 64, 0, DERIVE_KEY_MATERIAL | PARENT);
                }
                frontier[level] = cv;
                cv = key.0;
            }
        }
        let tail = blocks.remainder();
        let mut block = [0; 16];
        for (word, bytes) in block.iter_mut().zip(tail.chunks_exact(4)) {
            *word = u32::from_le_bytes(bytes.try_into().unwrap());
        }
        let offset = (bytes.len() - tail.len()) as u64;
        (Self { cv, block, offset, used: tail.len() as u32, reserved: 0 }, frontier)
    }
}

/// Search the canonical witness domain using an immutable, precompressed FS
/// prefix. The caller has observed the nonce; this function never changes it.
pub fn grind(
    prefix: &[u8],
    bits: usize,
    order: u32,
    purpose: Purpose,
    stream: &Arc<CudaStream>,
    pool: &CudaMemPool,
) -> CudaResult<Option<u32>> {
    assert!(bits <= 30 && prefix.len() % 4 == 0);
    let key = Key(purpose.key_words());
    let (state, frontier) = Prefix::new(prefix, key);
    let frontier = if frontier.is_empty() {
        None
    } else {
        let device =
            DeviceAllocation::alloc_async_from_pool(frontier.len() * 8, stream.clone(), pool)?;
        if let Some(mut staging) = pool.staging() {
            staging.copy(&device, frontier.as_flattened(), stream)?;
        } else {
            device.copy_from_host(frontier.as_flattened())?;
        }
        Some(device)
    };
    let frontier_ptr = frontier.as_ref().map_or(std::ptr::null(), DeviceAllocation::as_ptr);
    let found = DeviceAllocation::<u32>::alloc_async_from_pool(1024, stream.clone(), pool)?;
    let chunk = 1 << (bits + 2).min(25);
    let mut start = 0;
    while start < order {
        let count = (order - start).min(chunk);
        let blocks = count.div_ceil(256).min(1024);
        unsafe {
            cuda_check(blake3_pow_launch(
                &state,
                frontier_ptr,
                start,
                count,
                bits as u32,
                blocks,
                key,
                found.as_mut_ptr(),
                stream.as_raw(),
            ))?;
        }
        let witness =
            found.to_host_range_on(0..blocks as usize, stream)?.into_iter().min().unwrap();
        if witness != u32::MAX {
            return Ok(Some(witness));
        }
        start += count;
    }
    Ok(None)
}

/// The general path stores a chaining value, a pending block and a frontier per row.
/// Small rows absorbed in one tile use registers. CpuFull tiles span complete
/// blocks of a single chunk, so only the chaining value persists between tiles.
pub struct Blake3Rows {
    storage: Option<DeviceAllocation<u32>>,
    stream: Arc<CudaStream>,
    pool: CudaMemPool,
    log_n: usize,
    words: u64,
    total_words: u64,
    key: Key,
    fold_bottom: bool,
    cpu_full: bool,
}

impl Blake3Rows {
    const BLOCK_WORDS: usize = BLOCK_BYTES / size_of::<u32>();

    pub const fn single_tile_fast_path(total_words: u64) -> bool {
        total_words <= SINGLE_TILE_MAX_WORDS
    }

    pub fn storage_bytes(log_n: usize, total_words: u64) -> usize {
        let bytes = usize::try_from(total_words).unwrap().checked_mul(4).unwrap();
        Geometry::new(bytes).row_state_bytes() * (1usize << log_n)
    }

    /// Defer allocating persistent row state until a tile needs it.
    pub fn new(
        log_n: usize,
        total_words: u64,
        purpose: Purpose,
        stream: Arc<CudaStream>,
        pool: &CudaMemPool,
    ) -> Self {
        Self {
            storage: None,
            stream,
            pool: pool.clone(),
            log_n,
            words: 0,
            total_words,
            key: Key(purpose.key_words()),
            fold_bottom: false,
            cpu_full: false,
        }
    }

    pub fn fold_bottom_five(&mut self) {
        assert!(self.log_n >= 5);
        self.fold_bottom = true;
    }

    /// Select the CpuFull kernel before absorbing any blocks.
    pub fn use_cpu_full_blocks(&mut self) {
        const CHUNK_WORDS: u64 = (CHUNK_BYTES / size_of::<u32>()) as u64;
        const RESIDENT_LOG_ROWS: usize = 24;

        assert_eq!((self.log_n, self.words), (RESIDENT_LOG_ROWS, 0));
        assert!(
            (Self::BLOCK_WORDS as u64..=CHUNK_WORDS).contains(&self.total_words)
                && self.total_words % Self::BLOCK_WORDS as u64 == 0
        );
        self.cpu_full = true;
    }

    /// # Safety
    /// Tile contains width*2^log_n Montgomery fields; output contains eight raw
    /// word planes. Borrowed buffers stay live on this stream through completion
    /// and do not alias absorber storage. Tiles cover exactly total_words.
    pub unsafe fn absorb(
        &mut self,
        tile: *const c_void,
        width: usize,
        digests: *mut u32,
        stride: usize,
    ) -> CudaResult<()> {
        let stream = self.stream.as_raw();
        if self.cpu_full {
            assert!(
                width > 0
                    && width % Self::BLOCK_WORDS == 0
                    && width <= (self.total_words - self.words) as usize
            );
            if self.storage.is_none() {
                self.storage = Some(DeviceAllocation::alloc_async_from_pool(
                    DIGEST_ELEMS << self.log_n,
                    self.stream.clone(),
                    &self.pool,
                )?);
            }
            cuda_check(blake3_cpu_full(
                self.storage.as_ref().unwrap().as_mut_ptr(),
                tile,
                digests,
                self.words as u32,
                width as u32,
                self.total_words as u32,
                stride as u32,
                self.key,
                self.fold_bottom,
                Key(Purpose::Node.key_words()),
                stream,
            ))?;
            self.words += width as u64;
            return Ok(());
        }
        if self.words == 0
            && width as u64 == self.total_words
            && Self::single_tile_fast_path(self.total_words)
        {
            cuda_check(blake3_absorb_rows_single_tile(
                tile,
                digests,
                self.log_n as u32,
                width as u32,
                stride as u32,
                self.key,
                self.fold_bottom,
                Key(Purpose::Node.key_words()),
                stream,
            ))?;
            self.words += width as u64;
            return Ok(());
        }
        if self.storage.is_none() {
            self.storage = Some(DeviceAllocation::alloc_async_from_pool(
                Self::storage_bytes(self.log_n, self.total_words) / 4,
                self.stream.clone(),
                &self.pool,
            )?);
        }
        let storage = self.storage.as_ref().unwrap();
        let n = 1usize << self.log_n;
        cuda_check(blake3_absorb_rows(
            storage.as_mut_ptr(),
            storage.as_mut_ptr().add(8 * n),
            storage.as_mut_ptr().add(24 * n),
            self.words,
            tile,
            digests,
            self.log_n as u32,
            width as u32,
            stride as u32,
            self.total_words,
            self.key,
            self.fold_bottom,
            Key(Purpose::Node.key_words()),
            stream,
        ))?;
        self.words += width as u64;
        Ok(())
    }
}

/// # Safety
/// The digest planes and active layer match the Merkle heap layout and stay
/// live on the stream through completion.
pub(crate) unsafe fn node_layer(
    hashes: *mut u32,
    stride: usize,
    log_next: usize,
    levels: usize,
    inject: bool,
    stream: &CudaStream,
) -> CudaResult<()> {
    cuda_check(blake3_nodes(
        hashes,
        stride as u32,
        log_next as u32,
        levels as u32,
        inject,
        Key(Purpose::Node.key_words()),
        stream.as_raw(),
    ))
}

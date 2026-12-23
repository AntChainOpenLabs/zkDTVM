pub use stream::short::packed_short_trace;
pub use stream::{
    fill_stream_records, reverse_record, stream_record, stream_records, stream_storage_widths,
    ADJACENT,
};
pub use zero::trace_rows as zero_rows;

fn permutation_output(
    input: [u64; 25],
    captured: Option<rv64::native_record::CapturedPermutation>,
) -> Result<[u64; 25], &'static str> {
    if let Some(captured) = captured {
        if captured.input != input {
            return Err("captured Keccak input disagrees with replay");
        }
        return Ok(captured.output);
    }
    let mut output = input;
    tiny_keccak::keccakf(&mut output);
    Ok(output)
}

fn limbs<const N: usize>(value: u64) -> [F; N] {
    core::array::from_fn(|i| F::from_canonical_u16((value >> (16 * i)) as u16))
}

impl BlockAddress<F> {
    fn fill(&mut self, address: u64, bytes: &mut impl ByteRecord) {
        let block = (address as u16) / 32;
        self.block_lo = F::from_canonical_u16(block);
        self.upper = limbs(address >> 16);
        bytes.add_bit_range_check(block, 11);
    }
}

pub struct CopyCall {
    kind: Kind,
    step: u32,
    dst: u64,
    src: u64,
    len: usize,
    effects: Vec<CellEffect>,
}

impl CopyCall {
    pub fn new(
        step: u32,
        code: SyscallCode,
        immediate: u16,
        dst: u64,
        src: u64,
        mut read_cell: impl FnMut(u64) -> u64,
    ) -> Result<Self, &'static str> {
        if code == SyscallCode::STORE_U32_ZEXT256 {
            if immediate != 0 || !dst.is_multiple_of(32) || u32::try_from(src).is_err() {
                return Err("invalid RV64 STORE_U32_ZEXT256 arguments");
            }
            span::check_span(dst, 32)?;
            let effects = (0..4u16)
                .map(|site| CellEffect {
                    address: dst + 8 * u64::from(site),
                    step,
                    site,
                    write_kind: WriteKind::FullOverwrite,
                    before: 0,
                    after: if site == 0 { src } else { 0 },
                })
                .collect();
            return Ok(Self { kind: Kind::StoreU32Zext256, step, dst, src, len: 32, effects });
        }
        if code == SyscallCode::MEMSET_ZERO && immediate == 0 {
            return zero::call(step, dst, src, &mut read_cell);
        }
        if code == SyscallCode::REVERSE_COPY32 && immediate < 32 {
            let kind = if immediate == 0 { Kind::ReverseCopy32 } else { Kind::ShortReverse };
            return stream::call(kind, step, dst, src, 32 - usize::from(immediate), &mut read_cell);
        }
        if code == SyscallCode::MEMCPY_STREAM_IMM
            && immediate <= 255
            && !(immediate == 31 && (dst | src).is_multiple_of(8))
        {
            return stream::call(
                Kind::MemcpyStream,
                step,
                dst,
                src,
                usize::from(immediate) + 1,
                &mut read_cell,
            );
        }
        let kind = match (code, immediate) {
            (SyscallCode::MEMCPY_STREAM_IMM, 31) if (dst | src).is_multiple_of(8) => Kind::Copy32,
            (SyscallCode::UINT256_SWAP, 0) if (dst | src).is_multiple_of(32) && dst != src => {
                Kind::Swap256
            }
            _ => return Err("unsupported RV64 copy form"),
        };
        for base in [dst, src] {
            if !(32..=(1u64 << 48) - 32).contains(&base) {
                return Err("RV64 copy span outside RAM");
            }
        }
        let right: [u64; 4] = core::array::from_fn(|i| read_cell(src + 8 * i as u64));
        let mut effects = Vec::with_capacity(8);
        let mut push = |address, site, write_kind, before, after| {
            effects.push(CellEffect { address, step, site, write_kind, before, after })
        };
        if kind == Kind::Swap256 {
            let left: [u64; 4] = core::array::from_fn(|i| read_cell(dst + 8 * i as u64));
            for i in 0..4 {
                push(src + 8 * i as u64, i as u16, WriteKind::SubWrite, right[i], left[i]);
            }
            for i in 0..4 {
                push(dst + 8 * i as u64, (8 + i) as u16, WriteKind::SubWrite, left[i], right[i]);
            }
        } else {
            for (i, &v) in right.iter().enumerate() {
                push(src + 8 * i as u64, i as u16, WriteKind::Read, v, v);
            }
            for (i, &v) in right.iter().enumerate() {
                push(
                    dst + 8 * i as u64,
                    (MEMORY_STREAM_WRITE_SITE + i) as u16,
                    WriteKind::FullOverwrite,
                    0,
                    v,
                );
            }
        }
        Ok(Self { kind, step, dst, src, len: 32, effects })
    }
    pub fn effects(&self) -> &[CellEffect] {
        &self.effects
    }
    /// Heap storage retained by this call while its packet is open.
    pub fn owned_bytes(&self) -> usize {
        self.effects.capacity() * size_of::<CellEffect>()
    }
    pub fn kind(&self) -> Kind {
        self.kind
    }
    pub fn row_count(&self) -> usize {
        if self.kind == Kind::MemcpyStream {
            self.len.div_ceil(32)
        } else {
            1
        }
    }
}

pub fn trace(kind: Kind, calls: &[CopyCall]) -> Result<(HostTrace, ByteCounts), &'static str> {
    if calls.is_empty() || calls.iter().any(|call| call.kind != kind) {
        return Err("expected active homogeneous RV64 copy calls");
    }
    if kind == Kind::MemsetZero {
        return zero_rows(calls, false, None);
    }
    let width = width(kind);
    let total = calls
        .iter()
        .try_fold(0usize, |n, c| n.checked_add(c.row_count()))
        .ok_or("RV64 copy height")?;
    let height = total.checked_next_power_of_two().ok_or("RV64 copy height")?;
    let max_height = if matches!(kind, Kind::MemcpyStream | Kind::Copy32 | Kind::StoreU32Zext256) {
        19
    } else {
        23
    };
    if height > (1 << max_height) {
        return Err("RV64 copy source capacity");
    }
    let mut bytes = ByteCounts::default();
    let mut main = vec![F::zero(); total.checked_mul(width).ok_or("RV64 copy trace size")?];
    let mut rest = &mut main[..];
    for call in calls {
        let (slice, next) = rest.split_at_mut(call.row_count() * width);
        rest = next;
        fill_copy(kind, slice, call, &mut bytes);
    }
    let matrix =
        CompressedMatrix::new(RowMajorMatrix::new(main, width), PaddingRow::Zero { width }, height);
    Ok((matrix.into(), bytes))
}

fn fill_copy(kind: Kind, slice: &mut [F], call: &CopyCall, bytes: &mut ByteCounts) {
    let fill: Option<fn(&mut [F], &CopyCall, &mut ByteCounts)> = match kind {
        Kind::MemcpyStream => Some(stream::fill),
        Kind::ReverseCopy32 => Some(stream::reverse::fill),
        Kind::ShortReverse => Some(stream::short::fill),
        Kind::MemsetZero => Some(zero::fill),
        _ => None,
    };
    if let Some(fill) = fill {
        fill(slice, call, bytes);
        return;
    }
    fill_slots(
        kind,
        slice,
        call.step,
        call.dst,
        call.src,
        |i| call.effects[i].before,
        |i| call.effects[4 + i].before,
        bytes,
    );
}

fn fill_slots(
    kind: Kind,
    slice: &mut [F],
    step: u32,
    dst: u64,
    src: u64,
    right: impl Fn(usize) -> u64,
    left: impl Fn(usize) -> u64,
    bytes: &mut impl ByteRecord,
) {
    let step = limbs(u64::from(step));
    if kind == Kind::StoreU32Zext256 {
        let row: &mut StoreRow<F> = slice.borrow_mut();
        row.active = F::one();
        row.step = step;
        row.dst.fill(dst, bytes);
        row.value = limbs(src);
        return;
    }
    let right = core::array::from_fn(|i| limbs(right(i)));
    if kind == Kind::Copy32 {
        let row: &mut CopyRow<F> = slice.borrow_mut();
        row.active = F::one();
        row.step = step;
        row.src.fill(src, bytes);
        row.dst.fill(dst, bytes);
        row.cells = right;
    } else {
        let row: &mut SwapRow<F> = slice.borrow_mut();
        row.active = F::one();
        row.step = step;
        row.src.fill(src, bytes);
        row.dst.fill(dst, bytes);
        row.left = core::array::from_fn(|i| limbs(left(i)));
        row.right = right;
        let dl = limbs::<3>(dst);
        let sl = limbs::<3>(src);
        let i = (0..3).find(|&i| dl[i] != sl[i]).expect("distinct swap slots");
        row.different[i] = (dl[i] - sl[i]).inverse();
    }
}

/// Fixed-size snapshots use the VM's original cell order. Stores carry no cells,
/// a copy carries its source, and a swap carries destination then source.
pub struct CapturedCopy<const N: usize> {
    step: u32,
    dst: u64,
    src: u64,
    cells: [u64; N],
}

impl<const N: usize> CapturedCopy<N> {
    pub fn new(step: u32, dst: u64, src: u64, cells: &[u64]) -> Result<Self, &'static str> {
        span::check_span(dst, 32)?;
        match N {
            0 if dst.is_multiple_of(32) && u32::try_from(src).is_ok() => {}
            4 if (dst | src).is_multiple_of(8) => span::check_span(src, 32)?,
            8 if (dst | src).is_multiple_of(32) && dst != src => span::check_span(src, 32)?,
            _ => return Err("invalid RV64 captured copy"),
        }
        Ok(Self { step, dst, src, cells: cells.try_into().map_err(|_| "captured copy size")? })
    }

    pub fn owned_bytes(&self) -> usize {
        0
    }
}

pub fn captured_copy_trace<const N: usize>(
    kind: Kind,
    calls: &[CapturedCopy<N>],
    packed: bool,
    owner: Option<&PlaneOwner>,
) -> Result<(HostTrace, ByteCounts), &'static str> {
    let limit = match (kind, N) {
        (Kind::StoreU32Zext256, 0) | (Kind::Copy32, 4) => 19,
        (Kind::Swap256, 8) => 23,
        _ => return Err("captured RV64 copy profile"),
    };
    if calls.is_empty() || calls.len() > 1 << limit {
        return Err("captured RV64 copy height");
    }
    grouped_rows(
        calls,
        calls.len(),
        copy_storage_widths(kind)?,
        packed,
        owner,
        |_| 1,
        |output, group, bytes| {
            let start = if N == 8 { 4 } else { 0 };
            for c in group {
                fill_slots(
                    kind,
                    output.row()?,
                    c.step,
                    c.dst,
                    c.src,
                    |i| c.cells[start + i],
                    |i| c.cells[i],
                    bytes,
                );
            }
            Ok(())
        },
    )
}

impl CapturedCopy<8> {
    pub fn swap_record(&self) -> rv64::witness::FixedInput<8> {
        rv64::witness::FixedInput {
            dst: self.dst,
            src: self.src,
            step: self.step,
            mode: 0,
            cells: self.cells,
        }
    }
}

pub fn copy_storage_widths(kind: Kind) -> Result<Vec<u8>, &'static str> {
    match kind {
        Kind::ReverseCopy32 => Ok(stream::reverse::storage_widths()),
        Kind::ShortReverse => Ok(stream::short::storage_widths()),
        Kind::Copy32 => {
            let mut widths = vec![1; COPY_WIDTH];
            let row: &mut CopyRow<u8> = widths.as_mut_slice().borrow_mut();
            row.step.fill(2);
            for addr in [&mut row.src, &mut row.dst] {
                addr.quotient = 2;
                addr.upper.fill(2);
            }
            row.cells.fill([2; 4]);
            Ok(widths)
        }
        Kind::Swap256 => {
            let mut widths = vec![2; size_of::<SwapRow<u8>>()];
            let row: &mut SwapRow<u8> = widths.as_mut_slice().borrow_mut();
            row.active = 1;
            row.different.fill(4); // One nonzero inverse, anywhere in the 48-bit address.
            Ok(widths)
        }
        Kind::StoreU32Zext256 => {
            let mut widths = vec![2; size_of::<StoreRow<u8>>()];
            let row: &mut StoreRow<u8> = widths.as_mut_slice().borrow_mut();
            row.active = 1;
            Ok(widths)
        }
        _ => Err("unsupported packed RV64 copy kind"),
    }
}

/// Fill the original once, in narrow planes. The last physical cell of each
/// plane is zero and backs every virtual padding row, including partial tiles.
pub fn packed_copy_trace(
    kind: Kind,
    calls: &[CopyCall],
    owner: Option<&std::sync::Arc<prover_core::engine::working_set::Lease>>,
) -> Result<(HostTrace, ByteCounts), &'static str> {
    let max_height = if matches!(kind, Kind::Copy32 | Kind::StoreU32Zext256) { 19 } else { 23 };
    if calls.is_empty() || calls.len() > (1 << max_height) {
        return Err("invalid packed RV64 copy height");
    }
    let mut output = PlaneWriter::new(copy_storage_widths(kind)?, calls.len())?;
    let mut counts = ByteCounts::default();
    for call in calls {
        if call.kind() != kind {
            return Err("mixed packed RV64 copy calls");
        }
        fill_copy(kind, output.row()?, call, &mut counts);
    }
    Ok((output.finish(owner)?, counts))
}

type PlaneOwner = std::sync::Arc<prover_core::engine::working_set::Lease>;

// A single cache-sized tile avoids allocating a dense duplicate of the trace.
struct PlaneWriter {
    widths: Vec<u8>,
    offsets: Vec<usize>,
    data: Vec<u8>,
    scratch: Vec<F>,
    stored: usize,
    filled: usize,
}

impl PlaneWriter {
    const TILE: usize = 32;

    fn new(widths: Vec<u8>, stored: usize) -> Result<Self, &'static str> {
        if stored == 0 || stored > 1 << 23 {
            return Err("invalid packed row count");
        }
        let mut end = 0usize;
        let offsets = widths
            .iter()
            .map(|&w| {
                let w = usize::from(w);
                let start = end.next_multiple_of(w);
                end = start + (stored + 1) * w;
                start
            })
            .collect();
        let scratch = vec![F::zero(); Self::TILE.min(stored) * widths.len()];
        Ok(Self { widths, offsets, data: vec![0; end], scratch, stored, filled: 0 })
    }

    fn row(&mut self) -> Result<&mut [F], &'static str> {
        if self.filled >= self.stored {
            return Err("too many packed rows");
        }
        let index = self.filled % Self::TILE;
        if index == 0 && self.filled != 0 {
            self.flush(Self::TILE)?;
            self.scratch.fill(F::zero());
        }
        let w = self.widths.len();
        self.filled += 1;
        Ok(&mut self.scratch[index * w..(index + 1) * w])
    }

    fn flush(&mut self, n: usize) -> Result<(), &'static str> {
        let widths = &self.widths;
        let width = widths.len();
        let offsets = &self.offsets;
        let data = &mut self.data;
        let rows = &self.scratch[..n * width];
        for (col, (&w, &offset)) in widths.iter().zip(offsets).enumerate() {
            let start = offset + (self.filled - n) * usize::from(w);
            let dst = &mut data[start..start + n * usize::from(w)];
            pack_column(dst, rows, width, col, w)?;
        }
        Ok(())
    }

    fn finish(mut self, owner: Option<&PlaneOwner>) -> Result<HostTrace, &'static str> {
        if self.filled != self.stored {
            return Err("missing packed rows");
        }
        self.flush(1 + (self.stored - 1) % Self::TILE)?;
        Ok(self.into_trace(owner))
    }

    fn into_trace(self, owner: Option<&PlaneOwner>) -> HostTrace {
        use prover_core::engine::raw::{val_from_raw, MatrixId, Packed, PackedBytes};
        use std::sync::Arc;
        HostTrace::Packed(Arc::new(Packed {
            id: MatrixId::fresh(),
            bytes: PackedBytes::Owned(Arc::new(self.data)),
            widths: self.widths,
            offsets: self.offsets,
            stored: self.stored,
            height: self.stored.next_power_of_two(),
            lease: owner.cloned(),
            decode: val_from_raw,
        }))
    }
}

fn pack_column(
    dst: &mut [u8],
    rows: &[F],
    width: usize,
    col: usize,
    w: u8,
) -> Result<(), &'static str> {
    use p3_field::PrimeField32;
    use prover_core::engine::raw::val_to_raw;
    let values = rows.chunks_exact(width).map(|row| row[col]);
    match w {
        1 => {
            for (d, v) in dst.iter_mut().zip(values) {
                *d = u8::try_from(v.as_canonical_u32()).map_err(|_| "RV64 packed u8")?;
            }
        }
        2 => {
            for (d, v) in dst.chunks_exact_mut(2).zip(values) {
                let x = u16::try_from(v.as_canonical_u32()).map_err(|_| "RV64 packed u16")?;
                d.copy_from_slice(&x.to_ne_bytes());
            }
        }
        4 => {
            for (d, v) in dst.chunks_exact_mut(4).zip(values) {
                d.copy_from_slice(&val_to_raw(v));
            }
        }
        _ => unreachable!(),
    }
    Ok(())
}

// Each batch owns disjoint slices of every plane. Keep the final padding
// cell outside all slices. Dense callers receive disjoint row ranges instead.
struct RowGroup<'a> {
    widths: &'a [u8],
    planes: Vec<&'a mut [u8]>,
    dense: &'a mut [F],
    tile: Vec<F>,
    capacity: usize,
    written: usize,
    used: usize,
}

impl RowGroup<'_> {
    fn row(&mut self) -> Result<&mut [F], &'static str> {
        if self.written == self.capacity {
            return Err("too many grouped rows");
        }
        let width = self.widths.len();
        if self.planes.is_empty() {
            self.written += 1;
            return self.dense.split_off_mut(..width).ok_or("missing dense rows");
        }
        if self.used == self.tile.len() {
            self.flush()?;
            self.tile.fill(F::zero());
        }
        self.written += 1;
        self.used += width;
        Ok(&mut self.tile[self.used - width..self.used])
    }

    fn flush(&mut self) -> Result<(), &'static str> {
        if self.used == 0 {
            return Ok(());
        }
        let width = self.widths.len();
        let count = self.used / width;
        for (i, (&w, plane)) in self.widths.iter().zip(&mut self.planes).enumerate() {
            let dst = plane.split_off_mut(..count * usize::from(w)).ok_or("missing packed rows")?;
            pack_column(dst, &self.tile[..self.used], width, i, w)?;
        }
        self.used = 0;
        Ok(())
    }
}

fn grouped_rows<C: Sync>(
    calls: &[C],
    stored: usize,
    widths: Vec<u8>,
    packed: bool,
    owner: Option<&PlaneOwner>,
    rows: impl Fn(&C) -> usize,
    fill: impl Fn(
            &mut RowGroup<'_>,
            &[C],
            &mut crate::bytes::ByteBatch<'_, '_>,
        ) -> Result<(), &'static str>
        + Sync,
) -> Result<(HostTrace, ByteCounts), &'static str> {
    use crate::bytes::{try_fill_parallel, ByteBatch};
    use p3_maybe_rayon::prelude::*;
    let width = widths.len();
    if stored == 0 || width == 0 || stored > 1 << 23 {
        return Err("invalid grouped height");
    }
    let mut output = if packed { Some(PlaneWriter::new(widths.clone(), stored)?) } else { None };
    let mut main = if packed { Vec::new() } else { vec![F::zero(); stored * width] };
    let mut dense = main.as_mut_slice();
    // Bound plane descriptors and split only between calls to preserve scan state.
    let grain = if stored <= 256 { stored } else { stored.div_ceil(256).max(128) };
    let mut groups = Vec::new();
    let (mut start, mut count, mut total) = (0, 0, 0);
    for (i, c) in calls.iter().enumerate() {
        count += rows(c);
        if count < grain && i + 1 < calls.len() {
            continue;
        }
        let part = dense
            .split_off_mut(..if packed { 0 } else { count * width })
            .ok_or("group row extent")?;
        groups.push((
            &calls[start..=i],
            RowGroup {
                widths: &widths,
                planes: Vec::with_capacity(if packed { width } else { 0 }),
                dense: part,
                tile: Vec::new(),
                capacity: count,
                used: 0,
                written: 0,
            },
        ));
        total += count;
        start = i + 1;
        count = 0;
    }
    if total != stored {
        return Err("grouped row count");
    }
    if let Some(out) = &mut output {
        let mut rest = out.data.as_mut_slice();
        let mut end = 0;
        for (&w, &offset) in widths.iter().zip(&out.offsets) {
            let stride = usize::from(w);
            let _ = rest.split_off_mut(..offset - end).ok_or("plane alignment")?;
            for (_, g) in &mut groups {
                g.planes.push(rest.split_off_mut(..g.capacity * stride).ok_or("plane extent")?);
            }
            end = offset + stored * stride;
        }
    }
    let mut counts = ByteCounts::default();
    let work = |bytes: &mut ByteBatch<'_, '_>,
                scratch: &mut Vec<F>,
                (batch, mut group): (&[C], RowGroup<'_>)|
     -> Result<(), &'static str> {
        if packed {
            group.tile = std::mem::take(scratch);
            let tile = (4096 / width).clamp(1, PlaneWriter::TILE).min(group.capacity);
            group.tile.resize(tile * width, F::zero());
            group.tile.fill(F::zero());
        }
        fill(&mut group, batch, bytes)?;
        if group.written != group.capacity {
            return Err("incomplete row group");
        }
        group.flush()?;
        *scratch = group.tile;
        Ok(())
    };
    if groups.len() == 1 {
        work(&mut ByteBatch::Serial(&mut counts), &mut Vec::new(), groups.pop().unwrap())?;
    } else {
        try_fill_parallel(&mut counts, groups.into_par_iter(), work)?;
    }
    let trace = if let Some(out) = output {
        out.into_trace(owner)
    } else {
        CompressedMatrix::new(
            RowMajorMatrix::new(main, width),
            PaddingRow::Zero { width },
            stored.next_power_of_two(),
        )
        .into()
    };
    Ok((trace, counts))
}

#[cfg(test)]
#[test]
fn packed_copy_planes() {
    use p3_field::PrimeField32;
    fn bins(counts: ByteCounts) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        counts.visit_counts(|k, n| out.push((k, n)));
        out
    }
    for (kind, code, imm) in [
        (Kind::ReverseCopy32, SyscallCode::REVERSE_COPY32, 0),
        (Kind::Copy32, SyscallCode::MEMCPY_STREAM_IMM, 31),
        (Kind::Swap256, SyscallCode::UINT256_SWAP, 0),
        (Kind::StoreU32Zext256, SyscallCode::STORE_U32_ZEXT256, 0),
    ] {
        let mut calls = Vec::new();
        for i in 0..35u64 {
            let mut src = (0xabcd_u64 << 32) | 0xffff_ffe0;
            let mut dst = src ^ (32 << ((i % 3) * 16));
            if kind == Kind::ReverseCopy32 {
                src += i % 8;
                dst = 0x9abc_ffff_ffe1 + i % 8;
            } else if kind == Kind::StoreU32Zext256 {
                src = u64::from(u32::MAX) - i;
            }
            calls.push(
                CopyCall::new(u32::MAX - i as u32, code, imm, dst, src, |addr| {
                    if addr >> 32 == 0x9abc {
                        u64::MAX
                    } else {
                        addr.rotate_left(21) & 0x0f0f0f0f0f0f0f0f
                    }
                })
                .unwrap(),
            );
        }
        let (dense, a) = trace(kind, &calls).unwrap();
        let (packed, b) = packed_copy_trace(kind, &calls, None).unwrap();
        let HostTrace::Compressed(m) = dense else { panic!() };
        let HostTrace::Packed(p) = packed else { panic!() };
        assert_eq!(bins(a), bins(b));
        assert_eq!((p.height, p.stored), (64, 35));
        let w = width(kind);
        assert_eq!(w, p.widths.len());
        for c in 0..w {
            assert_eq!(p.offsets[c] % (p.widths[c] as usize), 0);
            for i in 0..64 {
                let x = if i < 35 { m.main.values[i * w + c] } else { F::zero() };
                assert_eq!(p.get(i, c), x, "row {i}, column {c}");
            }
        }
        if kind == Kind::ReverseCopy32 {
            assert!(
                (0..w).any(|c| p.widths[c] == 4 && p.get(0, c).as_canonical_u32() > 1_000_000_000)
            );
        }
        if kind == Kind::Swap256 {
            let row: &SwapRow<F> = m.main.values[2 * w..3 * w].borrow();
            assert_ne!(row.different[2], F::zero());
        }
    }
}

#[cfg(test)]
#[test]
fn numeric_plane_shapes() {
    let check = |(a, x): (HostTrace, ByteCounts), (b, y): (HostTrace, ByteCounts)| {
        let mut bins = Vec::new();
        let mut got = Vec::new();
        x.visit_counts(|k, n| bins.push((k, n)));
        y.visit_counts(|k, n| got.push((k, n)));
        assert_eq!(bins, got);
        let HostTrace::Compressed(m) = a else { panic!() };
        let HostTrace::Packed(p) = b else { panic!() };
        let w = p.widths.len();
        assert_eq!(m.main.values.len(), w * p.stored);
        for i in 0..=p.height {
            for c in 0..w {
                assert_eq!(
                    p.get(i, c),
                    m.main.values.get(i * w + c).copied().unwrap_or_else(F::zero)
                );
            }
        }
    };
    let dst = 0xabcd_ffff_ffe0;
    let src = 0x9876_ffff_ffe0;
    for n in [1, 31, 32, 33, 64] {
        for kind in [Kind::ShortShift, Kind::ProjectedDivRem] {
            let calls = (0..n)
                .map(|i| {
                    let (op, imm) = if kind == Kind::ShortShift {
                        (SyscallCode::UINT256_SAR, 0)
                    } else {
                        (SyscallCode::UINT256_DIVREM, (i % 4 + 1) as u16)
                    };
                    fixed::Call::new(u32::MAX - i, op, imm, dst, src, |a| {
                        if a >= dst {
                            u64::MAX
                        } else if a == src {
                            8 + u64::from(i) * 8
                        } else {
                            0
                        }
                    })
                    .unwrap()
                })
                .collect::<Vec<_>>();
            check(
                fixed::trace(kind, &calls).unwrap(),
                fixed::packed_trace(kind, &calls, None).unwrap(),
            );
        }
        for kind in [Kind::Shift256, Kind::Uint256MulLo, Kind::ShortMulLo] {
            let calls = (0..n)
                .map(|i| {
                    let (op, a, b) = if kind == Kind::Shift256 {
                        (SyscallCode::UINT256_SAR, dst, src)
                    } else {
                        let half = u64::from(i & 1) * 4;
                        (SyscallCode::UINT256_MUL_LO, dst + half, src + half)
                    };
                    fixed::Call::new(u32::MAX - i, op, 0, a, b, |addr| {
                        if addr >= dst {
                            u64::MAX
                        } else if kind == Kind::ShortMulLo {
                            if addr == src {
                                1 << (8 * (b & 4))
                            } else {
                                0
                            }
                        } else if addr == src {
                            // With a half-cell offset the input starts in the upper u32.
                            (u64::from(i % 32) * 8 + 7) << (8 * (b & 4))
                        } else {
                            0
                        }
                    })
                    .unwrap()
                })
                .collect::<Vec<_>>();
            check(
                fixed::trace(kind, &calls).unwrap(),
                fixed::packed_trace(kind, &calls, None).unwrap(),
            );
        }
        let calls = [jumpdest::Call::new(0x12345678, 0, src + 4, 0x1000, |a| match a {
            0x1000 => dst + 4,
            0x1008 => u64::from(n) * 32,
            _ => 0x7f5b_ffff_0060_5b7f,
        })
        .unwrap()];
        let (a, x, _) = jumpdest::trace(&calls).unwrap();
        let (b, y, _) = jumpdest::trace_rows(&calls, true, None).unwrap();
        check((a, x), (b, y));
    }
}

#[cfg(test)]
#[test]
fn grouped_planes_match_serial_rows() {
    // Compare a parallel packet with concatenated serial groups, including
    // partial tiles, cross-cell addresses, zero padding and Byte multiplicities.
    fn check<C>(calls: &[C], trace: impl Fn(&[C], bool) -> (HostTrace, ByteCounts)) {
        let (HostTrace::Packed(p), counts) = trace(calls, true) else { panic!() };
        let mut bins = std::collections::BTreeMap::<usize, usize>::new();
        let mut i = 0;
        let width = p.widths.len();
        for part in calls.chunks(53) {
            let (HostTrace::Compressed(m), bytes) = trace(part, false) else { panic!() };
            bytes.visit_counts(|k, n| *bins.entry(k).or_default() += n);
            for row in m.main.values.chunks_exact(width) {
                for (j, &v) in row.iter().enumerate() {
                    assert_eq!(p.get(i, j), v, "row {i} column {j}");
                }
                i += 1;
            }
        }
        assert_eq!(i, p.stored);
        for r in i..p.height {
            for j in 0..width {
                assert_eq!(p.get(r, j), F::zero());
            }
        }
        counts.visit_counts(|k, n| assert_eq!(bins.remove(&k).unwrap_or(0), n));
        assert!(bins.values().all(|&n| n == 0));
    }
    let zero = (0..513u64)
        .map(|i| {
            CopyCall::new(
                i as u32,
                SyscallCode::MEMSET_ZERO,
                0,
                0x1234_ffff_fff8 + i % 8,
                1 + i % 256,
                |_| u64::MAX,
            )
            .unwrap()
        })
        .collect::<Vec<_>>();
    check(&zero, |c, p| zero_rows(c, p, None).unwrap());
    let scans = (0..385u32)
        .map(|i| {
            rlp::Call::new(i, (i % 2) as u16, 0x1000, 0x1_ffff_fffc, |a| match a {
                0x1000 => 0x2_ffff_fff8,
                0x1008 => (if i % 3 == 0 { 17 } else { 0x10001 }) << 32,
                _ => 0x8080_8080_8080_8080,
            })
            .unwrap()
        })
        .collect::<Vec<_>>();
    check(&scans, |c, p| rlp::trace_rows(c, p, None).unwrap());
    let jumps = (0..257u32)
        .map(|i| {
            jumpdest::Call::new(i, 0, 0x2_ffff_ffe4, 0x1000, |a| match a {
                0x1000 => 0x1_ffff_fffc,
                0x1008 => 32 * (1 + u64::from(i % 4)),
                _ => 0x7f5b_6160_5bff_5b01,
            })
            .unwrap()
        })
        .collect::<Vec<_>>();
    check(&jumps, |c, p| {
        let (m, b, _) = jumpdest::trace_rows(c, p, None).unwrap();
        (m, b)
    });
}

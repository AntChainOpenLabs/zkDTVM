//! Tiled native fractional GKR. Raw leaves retain their typed storage, and
//! immutable tree levels and folded generations have independent host leases.
use crate::pcs_config::{BackendChallenge as E, BackendVal as F};
use cuda_kernels::{
    cuda_sum::reduce_uniform_lanes,
    cudart::{
        allocation::{DeviceAllocation, HostUpload, PinnedSlabPool},
        binding::{cudaMemcpyAsync, cudaMemcpyKind_cudaMemcpyDeviceToDevice},
        error::cuda_check,
        memory_pool::CudaMemPool,
        stream::CudaStream,
    },
    ops::{
        common::get_evals_serial_ext_cuda,
        terminal::{
            gkr_patch_addresses_cuda, terminal_add_pair_cuda, terminal_gkr_find_misses_cuda,
            terminal_gkr_fold_cuda, terminal_gkr_message_cuda, terminal_merge_parent_spans_cuda,
            terminal_merge_rows_cuda, GkrAddressWindow, GkrParentSpan, GkrRows, GkrSpan,
            NativeLeafSpan, TerminalSource,
        },
    },
};
use p3_field::{AbstractExtensionField, AbstractField, PrimeField32};
use prover_core::engine::{
    gkr::{
        merge_fraction, relation, seal_round, seal_scale, Denominators, GkrProof, InputClaim,
        Layer, LeafBlock, LeafRun, Multiplicity, ProverLayers,
    },
    multilinear::eq,
    sumcheck::SumcheckTranscript,
    working_set::{Lease, WorkingSet},
};
use std::{
    cell::{Cell, RefCell},
    ops::Range,
    ptr,
    sync::Arc,
    time::Instant,
};

const BLOCK: usize = 256;
const PARENT_BATCH_ROWS: usize = 1024 * BLOCK;
const PARENT_BATCH_SPANS: usize = 128;

struct HostRows<const N: usize> {
    rows: Vec<[E; N]>,
    _lease: Lease,
}

enum Values<const N: usize> {
    Constant([E; N]),
    Host(Arc<HostRows<N>>, usize),
    Device(Arc<DeviceAllocation<[E; N]>>, usize),
}

impl<const N: usize> Values<N> {
    fn slice(&self, offset: usize) -> Self {
        match self {
            Self::Constant(row) => Self::Constant(*row),
            Self::Host(values, start) => Self::Host(Arc::clone(values), start + offset),
            Self::Device(values, start) => Self::Device(Arc::clone(values), start + offset),
        }
    }
}

struct Slots<T> {
    items: Vec<T>,
    storage: Option<Lease>,
}

impl<T> Slots<T> {
    fn new() -> Self {
        Self { items: Vec::new(), storage: None }
    }

    fn push(&mut self, value: T, host: &Arc<WorkingSet>) -> Result<(), &'static str> {
        if self.items.len() == self.items.capacity() {
            let cap = (2 * self.items.len()).max(4);
            let storage = host
                .reserve(cap * size_of::<T>(), "terminal GKR span metadata")
                .map_err(|_| "terminal GKR span metadata exceeds host budget")?;
            self.items.reserve_exact(cap - self.items.len());
            self.storage = Some(storage);
        }
        self.items.push(value);
        Ok(())
    }
}

pub(crate) struct Plane<const N: usize> {
    spans: Slots<(usize, Values<N>)>,
    height: usize,
    retired: usize,
}

impl<const N: usize> Plane<N> {
    pub(crate) fn new() -> Self {
        Self { spans: Slots::new(), height: 0, retired: 0 }
    }

    fn push(
        &mut self,
        len: usize,
        value: Values<N>,
        host: &Arc<WorkingSet>,
    ) -> Result<(), &'static str> {
        self.height += len;
        if let Some((end, Values::Constant(last))) = self.spans.items.last_mut() {
            if matches!(&value, Values::Constant(next) if last == next) {
                *end = self.height;
                return Ok(());
            }
        }
        self.spans.push((self.height, value), host)
    }
}

/// A row view returns a whole constant interval when available; variable
/// ranges are copied only into the transfer window about to be submitted.
trait Rows<const N: usize> {
    fn height(&self) -> usize;
    fn descriptor_bytes(&self, rows: Range<usize>) -> usize;
    fn constant(&self, start: usize) -> Option<(usize, [E; N])>;
    fn at(&self, row: usize, d: &Device<'_>) -> Result<[E; N], &'static str>;
    fn window(
        &self,
        rows: Range<usize>,
        d: &Device<'_>,
        use_window: &mut dyn FnMut(Window) -> Result<(), &'static str>,
    ) -> Result<(), &'static str>;
    fn retire_before(&mut self, _: usize) -> usize {
        0
    }
    fn parent_tile_end(&self, _: usize, end: usize) -> usize {
        end
    }
    fn supports_sparse_parent_window(&self) -> bool {
        true
    }
}

type Window = GkrRows<E>;

fn dense(values: *const E, width: usize) -> Window {
    Window {
        leaves: TerminalSource::EMPTY,
        spans: ptr::null(),
        values,
        count: 0,
        packed: 1,
        stride: width as u32,
    }
}

impl<const N: usize> Rows<N> for Plane<N> {
    fn retire_before(&mut self, end: usize) -> usize {
        let mut bytes = 0;
        while let Some((last, value)) = self.spans.items.get_mut(self.retired) {
            if *last > end {
                break;
            }
            bytes += match value {
                Values::Device(rows, _) if Arc::strong_count(rows) == 1 => rows.byte_len(),
                _ => 0,
            };
            *value = Values::Constant([E::zero(); N]);
            self.retired += 1;
        }
        bytes
    }
    fn height(&self) -> usize {
        self.height
    }
    fn parent_tile_end(&self, start: usize, end: usize) -> usize {
        let spans = &self.spans.items;
        let first = spans.partition_point(|&(end, _)| end <= start);
        let mut at = spans[first].0;
        for (last, values) in &spans[first + 1..] {
            if at >= end {
                break;
            }
            if matches!(values, Values::Constant(_)) && last - at >= 2 * BLOCK {
                return at;
            }
            at = *last;
        }
        end
    }
    fn descriptor_bytes(&self, rows: Range<usize>) -> usize {
        let spans = &self.spans.items;
        let first = spans.partition_point(|&(end, _)| end <= rows.start);
        let last = spans.partition_point(|&(end, _)| end < rows.end);
        (last - first + 1) * size_of::<GkrSpan<E>>()
    }
    fn constant(&self, first: usize) -> Option<(usize, [E; N])> {
        let spans = &self.spans.items;
        let (end, value) = &spans[spans.partition_point(|&(end, _)| end <= first)];
        match value {
            Values::Constant(value) => Some((*end, *value)),
            _ => None,
        }
    }

    fn at(&self, row: usize, d: &Device<'_>) -> Result<[E; N], &'static str> {
        let spans = &self.spans.items;
        let i = spans.partition_point(|&(end, _)| end <= row);
        let offset = row - if i == 0 { 0 } else { spans[i - 1].0 };
        match &spans[i].1 {
            Values::Constant(v) => Ok(*v),
            Values::Host(v, first) => Ok(v.rows[first + offset]),
            Values::Device(v, first) => v
                .to_host_range_on(first + offset..first + offset + 1, d.stream)
                .map(|v| v[0])
                .map_err(|_| "terminal GKR endpoint read"),
        }
    }

    fn window(
        &self,
        rows: Range<usize>,
        d: &Device<'_>,
        use_window: &mut dyn FnMut(Window) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        let spans = &self.spans.items;
        let index = spans.partition_point(|&(end, _)| end <= rows.start);
        let last = spans.partition_point(|&(end, _)| end < rows.end);
        let base = if index == 0 { 0 } else { spans[index - 1].0 };
        if rows.end <= spans[index].0 {
            let offset = rows.start - base;
            match &spans[index].1 {
                Values::Device(values, first) => {
                    return use_window(dense(
                        values.as_ptr().wrapping_add(first + offset).cast(),
                        N,
                    ));
                }
                _ => (),
            }
        }
        let mut first = base;
        let words = spans[index..=last]
            .iter()
            .map(|(end, values)| {
                let len = (*end).min(rows.end) - first.max(rows.start);
                first = *end;
                len * match values {
                    Values::Host(..) => N,
                    _ => 0,
                }
            })
            .sum::<usize>();
        let staging = (words != 0).then(|| d.alloc::<E>(words)).transpose()?;
        let count = last - index + 1;
        let mut descriptors = Vec::with_capacity(count);
        let mut upload =
            staging.as_ref().map(|_| HostUpload::new(Vec::new(), (), d.stream, d.pool));
        let (mut base, mut word) = (base, 0);
        for (end, values) in &spans[index..=last] {
            let lo = rows.start.max(base) - base;
            let hi = rows.end.min(*end) - base;
            let mut constant = [E::zero(); 4];
            let (values, stride) = match values {
                Values::Constant(row) => {
                    constant[..N].copy_from_slice(row);
                    (ptr::null(), 0)
                }
                Values::Device(v, first) => (v.as_ptr().wrapping_add(first + lo).cast(), N),
                Values::Host(v, first) => {
                    upload.as_mut().unwrap().source.push(Arc::clone(v));
                    let data = staging.as_ref().unwrap();
                    let src = v.rows[first + lo..first + hi].as_flattened();
                    unsafe { data.enqueue_copy_from_host_at(word, src) }
                        .map_err(|_| "terminal GKR dense upload")?;
                    let ptr = data.as_ptr().wrapping_add(word);
                    word += src.len();
                    (ptr, N)
                }
            };
            descriptors.push(GkrSpan {
                end: (base + hi - rows.start) as u32,
                stride: stride as u32,
                values,
                constant,
            });
            base = *end;
        }
        if let Some(upload) = &mut upload {
            upload.record_dma().map_err(|_| "terminal GKR source upload event")?;
        }
        if count > 1 || words == 0 {
            let spans = d.enqueue_descriptors(&descriptors)?;
            use_window(Window {
                spans: spans.as_ptr(),
                count: count as u32,
                ..dense(ptr::null(), N)
            })?;
        } else {
            use_window(dense(descriptors[0].values, N))?;
        }
        if let Some(upload) = upload {
            upload.complete().map_err(|_| "terminal GKR source window retirement")?;
        }
        Ok(())
    }
}

enum Leaves {
    Constant([E; 2]),
    Typed(LeafBlock<E>, Lease),
    Device(DeviceLeaves),
}

/// A contiguous set of coefficients in a single stream-owned allocation.
pub(crate) struct LeafPlane<T: Copy> {
    owner: Arc<DeviceAllocation<T>>,
    start: usize,
    len: usize,
}

impl<T: Copy> From<DeviceAllocation<T>> for LeafPlane<T> {
    fn from(owner: DeviceAllocation<T>) -> Self {
        let len = owner.len();
        Self { owner: Arc::new(owner), start: 0, len }
    }
}

impl<T: Copy> LeafPlane<T> {
    pub(crate) fn take(&mut self, len: usize) -> Self {
        assert!(len <= self.len);
        let plane = Self { owner: Arc::clone(&self.owner), start: self.start, len };
        self.start += len;
        self.len -= len;
        plane
    }
    pub(crate) fn as_mut_ptr(&self) -> *mut T {
        self.owner.as_mut_ptr().wrapping_add(self.start)
    }
    fn as_ptr(&self) -> *const T {
        self.as_mut_ptr()
    }
    fn byte_len(&self) -> usize {
        self.len * size_of::<T>()
    }
    fn to_host_range_on(
        &self,
        range: Range<usize>,
        stream: &CudaStream,
    ) -> cuda_kernels::cudart::error::CudaResult<Vec<T>>
    where
        T: cuda_kernels::cudart::allocation::DevicePlain,
    {
        assert!(range.end <= self.len);
        self.owner.to_host_range_on(self.start + range.start..self.start + range.end, stream)
    }
    fn to_host_vec_on(&self, stream: &CudaStream) -> cuda_kernels::cudart::error::CudaResult<Vec<T>>
    where
        T: cuda_kernels::cudart::allocation::DevicePlain,
    {
        self.to_host_range_on(0..self.len, stream)
    }
}

pub(crate) enum DeviceMultiplicity {
    Constant(u32),
    Base(LeafPlane<F>),
    Extension,
}

pub(crate) struct DeviceDictionary {
    pub host: Arc<Vec<E>>,
    pub device: DeviceAllocation<E>,
    pub _lease: Lease,
}

pub(crate) struct DeviceLeaves {
    pub len: usize,
    pub multiplicity: DeviceMultiplicity,
    pub ext: LeafPlane<E>,
    pub codes: Option<(LeafPlane<u32>, Arc<DeviceDictionary>)>,
    pub literals: Option<DeviceAllocation<E>>,
}

pub(crate) enum LeafBatch {
    #[cfg(test)]
    Host(usize, LeafBlock<E>),
    Device(DeviceLeaves),
}

impl DeviceLeaves {
    fn ext_len(&self) -> usize {
        usize::from(matches!(self.multiplicity, DeviceMultiplicity::Extension)) * self.len
    }

    fn literal_source(&self) -> (&DeviceAllocation<E>, usize) {
        self.literals
            .as_ref()
            .map_or((&*self.ext.owner, self.ext.start + self.ext_len()), |values| (values, 0))
    }

    fn span(&self, offset: usize, span: &mut NativeLeafSpan<E>) {
        match &self.multiplicity {
            DeviceMultiplicity::Constant(m) => {
                span.kind = 1;
                span.scalar = *m;
            }
            DeviceMultiplicity::Base(m) => {
                span.kind = 4;
                span.multiplicity = m.as_ptr().wrapping_add(offset).cast();
            }
            DeviceMultiplicity::Extension => {
                span.kind = 3;
                span.multiplicity = self.ext.as_ptr().wrapping_add(offset).cast();
            }
        }
        if let Some((codes, dictionary)) = &self.codes {
            span.addresses = codes.as_ptr().wrapping_add(offset);
            span.dictionary_len = dictionary.host.len() as u32;
            span.dictionary = dictionary.device.as_ptr().cast();
            span.denominators = self.literals.as_ref().map_or(ptr::null(), |v| v.as_ptr().cast());
        } else {
            let (values, start) = self.literal_source();
            span.denominators = values.as_ptr().wrapping_add(start + offset).cast();
        }
    }

    fn bytes(&self) -> usize {
        self.ext.byte_len()
            + self.codes.as_ref().map_or(0, |(v, _)| v.byte_len())
            + self.literals.as_ref().map_or(0, DeviceAllocation::byte_len)
            + if let DeviceMultiplicity::Base(m) = &self.multiplicity { m.byte_len() } else { 0 }
    }

    pub(crate) fn park(&self, stream: &Arc<CudaStream>) -> Result<LeafBlock<E>, &'static str> {
        let polys =
            self.ext.to_host_vec_on(stream).map_err(|_| "terminal GKR parked field planes")?;
        let multiplicity = match &self.multiplicity {
            DeviceMultiplicity::Constant(m) => Multiplicity::Constant(*m),
            DeviceMultiplicity::Base(m) => Multiplicity::Base(
                m.to_host_vec_on(stream)
                    .map_err(|_| "terminal GKR parked base multiplicity")?
                    .into_iter()
                    .map(|x| x.as_canonical_u32())
                    .collect(),
            ),
            DeviceMultiplicity::Extension => Multiplicity::Extension(polys[..self.len].to_vec()),
        };
        let denominators = if let Some((codes, dictionary)) = &self.codes {
            Denominators::Indexed {
                addresses: codes
                    .to_host_vec_on(stream)
                    .map_err(|_| "terminal GKR parked addresses")?,
                dictionary: Arc::clone(&dictionary.host),
                exceptions: self
                    .literals
                    .as_ref()
                    .map(|v| v.to_host_vec_on(stream))
                    .transpose()
                    .map_err(|_| "terminal GKR parked exceptions")?
                    .unwrap_or_default(),
            }
        } else if let Some(literals) = &self.literals {
            Denominators::Literal(
                literals.to_host_vec_on(stream).map_err(|_| "terminal GKR literal download")?,
            )
        } else {
            let values = &polys[self.ext_len()..];
            Denominators::Literal(values.to_vec())
        };
        Ok(LeafBlock { multiplicity, denominators })
    }
}

struct LeafRows(Slots<(usize, Leaves)>, usize, Option<Arc<DeviceDictionary>>);

impl Rows<2> for LeafRows {
    fn height(&self) -> usize {
        self.1
    }
    fn descriptor_bytes(&self, rows: Range<usize>) -> usize {
        let spans = &self.0.items;
        let first = spans.partition_point(|&(end, _)| end <= rows.start);
        let last = spans.partition_point(|&(end, _)| end < rows.end);
        (last - first + 1) * size_of::<NativeLeafSpan<E>>()
    }

    fn parent_tile_end(&self, start: usize, end: usize) -> usize {
        let spans = &self.0.items;
        let first = spans.partition_point(|&(end, _)| end <= start);
        let mut at = spans[first].0;
        for (last, leaves) in &spans[first + 1..] {
            if at >= end {
                break;
            }
            if matches!(leaves, Leaves::Constant(_)) && last - at >= 2 * BLOCK {
                return at;
            }
            at = *last;
        }
        end
    }

    fn constant(&self, first: usize) -> Option<(usize, [E; 2])> {
        let spans = &self.0.items;
        let (end, values) = &spans[spans.partition_point(|&(end, _)| end <= first)];
        match values {
            Leaves::Constant(v) => Some((*end, *v)),
            _ => None,
        }
    }

    fn at(&self, row: usize, d: &Device<'_>) -> Result<[E; 2], &'static str> {
        let spans = &self.0.items;
        let i = spans.partition_point(|&(end, _)| end <= row);
        let offset = row - if i == 0 { 0 } else { spans[i - 1].0 };
        Ok(match &spans[i].1 {
            Leaves::Constant(v) => *v,
            Leaves::Typed(v, _) => v.get(offset),
            // This reader is only reached for the final scalar/pair. The
            // normal descent reads the device descriptor directly.
            Leaves::Device(v) => {
                let get_e = |at| {
                    v.ext
                        .to_host_range_on(at..at + 1, d.stream)
                        .map(|x| x[0])
                        .map_err(|_| "terminal GKR leaf endpoint")
                };
                let m = match &v.multiplicity {
                    DeviceMultiplicity::Constant(m) => E::from_canonical_u32(*m),
                    DeviceMultiplicity::Base(m) => E::from_base(
                        m.to_host_range_on(offset..offset + 1, d.stream)
                            .map_err(|_| "terminal GKR leaf multiplicity endpoint")?[0],
                    ),
                    DeviceMultiplicity::Extension => get_e(offset)?,
                };
                let denominator = if let Some((codes, dictionary)) = &v.codes {
                    let index = codes
                        .to_host_range_on(offset..offset + 1, d.stream)
                        .map_err(|_| "terminal GKR leaf address endpoint")?[0];
                    if let Some(value) = dictionary.host.get(index as usize) {
                        *value
                    } else {
                        let at = index as usize - dictionary.host.len();
                        v.literals
                            .as_ref()
                            .ok_or("terminal GKR leaf exception")?
                            .to_host_range_on(at..at + 1, d.stream)
                            .map_err(|_| "terminal GKR literal endpoint")?[0]
                    }
                } else {
                    let (values, start) = v.literal_source();
                    let at = start + offset;
                    values
                        .to_host_range_on(at..at + 1, d.stream)
                        .map(|v| v[0])
                        .map_err(|_| "terminal GKR leaf denominator endpoint")?
                };
                [m, denominator]
            }
        })
    }

    fn window(
        &self,
        rows: Range<usize>,
        d: &Device<'_>,
        use_window: &mut dyn FnMut(Window) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        let mut first = rows.start;
        let spans = &self.0.items;
        let index = spans.partition_point(|&(end, _)| end <= first);
        let mut base = if index == 0 { 0 } else { spans[index - 1].0 };
        let (mut words, mut exts, mut pairs) = (Vec::new(), Vec::new(), Vec::new());
        let mut descriptors = Vec::new();
        for (end, values) in &spans[index..] {
            let last = rows.end.min(*end);
            let mut span = NativeLeafSpan {
                end: (last - rows.start) as u32,
                kind: 0,
                scalar: 0,
                dictionary_len: 0,
                literal_stride: 0,
                repeated: [E::zero(); 2],
                multiplicity: ptr::null(),
                addresses: ptr::null(),
                dictionary: ptr::null(),
                denominators: ptr::null(),
            };
            match values {
                Leaves::Constant(v) => span.repeated = *v,
                Leaves::Device(v) => v.span(first - base, &mut span),
                Leaves::Typed(v, _lease) => {
                    let range = first - base..last - base;
                    match &v.multiplicity {
                        Multiplicity::Constant(m) => {
                            span.kind = 1;
                            span.scalar = *m;
                        }
                        Multiplicity::Base(m) => {
                            span.kind = 2;
                            let m = d.upload_slice(&m[range.clone()])?;
                            span.multiplicity = m.as_ptr().cast();
                            words.push(m);
                        }
                        Multiplicity::Extension(m) => {
                            span.kind = 3;
                            let m = d.upload_slice(&m[range.clone()])?;
                            span.multiplicity = m.as_ptr().cast();
                            exts.push(m);
                        }
                    }
                    let denominators = match &v.denominators {
                        Denominators::Literal(v) => d.upload_slice(&v[range])?,
                        Denominators::Indexed { addresses, dictionary, exceptions } => {
                            let device_dict =
                                self.2.as_ref().ok_or("terminal GKR indexed leaf dictionary")?;
                            span.dictionary_len = dictionary.len() as u32;
                            span.dictionary = device_dict.device.as_ptr().cast();
                            let addresses = &addresses[range];
                            let codes = d.upload_slice(addresses)?;
                            span.addresses = codes.as_ptr();
                            words.push(codes);
                            // The producer appends literal pairs in leaf order.
                            // A sliced span must not re-upload the other pairs.
                            let literals = if exceptions.is_empty() {
                                0..0
                            } else {
                                let mut misses =
                                    addresses.iter().copied().filter(|&a| a >= span.dictionary_len);
                                misses.next().map_or(0..0, |first| {
                                    (first - span.dictionary_len) as usize
                                        ..(misses.next_back().unwrap_or(first)
                                            - span.dictionary_len
                                            + 1) as usize
                                })
                            };
                            span.literal_stride = literals.start as u32;
                            d.upload_slice(&exceptions[literals])?
                        }
                    };
                    span.denominators = denominators.as_ptr().cast();
                    pairs.push(denominators);
                }
            }
            descriptors.push(span);
            if last == rows.end {
                break;
            }
            first = last;
            base = *end;
        }
        let count = descriptors.len() as u32;
        let spans = d.enqueue_descriptors(&descriptors)?;
        let source = TerminalSource { spans: spans.as_ptr().cast(), count };
        use_window(Window { leaves: source, ..dense(ptr::null(), 2) })
    }
}

// Rebuild the lowest fraction generation from already typed leaves in the
// requesting window. Upper construction and descent share the same view.
struct LeafParents<'a>(&'a LeafRows);

impl Rows<2> for LeafParents<'_> {
    fn height(&self) -> usize {
        self.0.height() / 2
    }

    fn supports_sparse_parent_window(&self) -> bool {
        false
    }

    fn descriptor_bytes(&self, rows: Range<usize>) -> usize {
        rows.len() * size_of::<[E; 2]>() + self.0.descriptor_bytes(2 * rows.start..2 * rows.end)
    }

    fn parent_tile_end(&self, start: usize, end: usize) -> usize {
        self.0.parent_tile_end(2 * start, 2 * end).div_ceil(2)
    }

    fn constant(&self, start: usize) -> Option<(usize, [E; 2])> {
        let (end, value) = self.0.constant(2 * start)?;
        (end / 2 > start).then(|| (end / 2, merge_fraction(value, value)))
    }

    fn at(&self, row: usize, d: &Device<'_>) -> Result<[E; 2], &'static str> {
        Ok(merge_fraction(self.0.at(2 * row, d)?, self.0.at(2 * row + 1, d)?))
    }

    fn window(
        &self,
        rows: Range<usize>,
        d: &Device<'_>,
        use_window: &mut dyn FnMut(Window) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        let values = d.merge_rows(self.0, 2 * rows.start..2 * rows.end)?;
        use_window(dense(values.as_ptr().cast(), 2))
    }
}

struct Pairs<R>(R);

impl<R: Rows<2>> Rows<4> for Pairs<R> {
    fn retire_before(&mut self, end: usize) -> usize {
        self.0.retire_before(2 * end)
    }
    fn height(&self) -> usize {
        self.0.height() / 2
    }
    fn descriptor_bytes(&self, rows: Range<usize>) -> usize {
        self.0.descriptor_bytes(2 * rows.start..2 * rows.end)
    }
    fn constant(&self, first: usize) -> Option<(usize, [E; 4])> {
        let (end, [num, denom]) = self.0.constant(2 * first)?;
        (end / 2 > first).then_some((end / 2, [num, denom, num, denom]))
    }
    fn at(&self, row: usize, d: &Device<'_>) -> Result<[E; 4], &'static str> {
        let [left_num, left_denom] = self.0.at(2 * row, d)?;
        let [right_num, right_denom] = self.0.at(2 * row + 1, d)?;
        Ok([left_num, left_denom, right_num, right_denom])
    }
    fn window(
        &self,
        rows: Range<usize>,
        d: &Device<'_>,
        use_window: &mut dyn FnMut(Window) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        self.0.window(2 * rows.start..2 * rows.end, d, &mut |mut input| {
            input.packed = 2;
            use_window(input)
        })
    }
}

fn prefix_weight(point: &[E], index: usize) -> E {
    point
        .iter()
        .enumerate()
        .map(|(i, &z)| if index >> (point.len() - 1 - i) & 1 != 0 { z } else { E::one() - z })
        .product()
}

/// Mass of Boolean addresses less than bound, without expanding a repeated run.
fn prefix_mass(point: &[E], bound: usize) -> E {
    if bound == 1 << point.len() {
        return E::one();
    }
    let mut prefix = E::one();
    let mut mass = E::zero();
    for (i, &z) in point.iter().enumerate() {
        if bound >> (point.len() - 1 - i) & 1 != 0 {
            mass += prefix * (E::one() - z);
            prefix *= z;
        } else {
            prefix *= E::one() - z;
        }
    }
    mass
}

struct Device<'a> {
    host: &'a Arc<WorkingSet>,
    stream: &'a Arc<CudaStream>,
    pool: &'a CudaMemPool,
    rows: usize,
    bytes: usize,
    retired: Cell<usize>,
    parked: Cell<usize>,
    merges: Cell<usize>,
    uploads: RefCell<Option<PinnedSlabPool>>,
}

#[derive(Default)]
struct RoundSum {
    eq: Option<DeviceAllocation<E>>,
    sum: Option<(DeviceAllocation<E>, DeviceAllocation<E>)>,
}

impl RoundSum {
    fn eq(
        &mut self,
        d: &Device<'_>,
        point: &[E],
        n: usize,
    ) -> Result<&DeviceAllocation<E>, &'static str> {
        if self.eq.as_ref().is_none_or(|eq| eq.len() != n) {
            self.eq = None;
            let input = d.enqueue_descriptors(point)?;
            let eq = d.alloc::<E>(n)?;
            unsafe {
                get_evals_serial_ext_cuda(
                    n as u32,
                    point.len() as u32,
                    0,
                    input.as_ptr().cast(),
                    eq.as_mut_ptr().cast(),
                    d.stream,
                    d.pool,
                )
                .map_err(|_| "CUDA equality polynomial launch")?;
            }
            self.eq = Some(eq);
        }
        Ok(self.eq.as_ref().unwrap())
    }

    fn accumulate(
        &mut self,
        d: &Device<'_>,
        partial: DeviceAllocation<E>,
        blocks: usize,
        weight: E,
    ) -> Result<(), &'static str> {
        if self.sum.is_none() {
            self.sum = Some((d.enqueue_descriptors(&[E::zero(); 2])?, d.alloc(2)?));
        }
        let (total, tile) = self.sum.as_ref().unwrap();
        cuda_check(unsafe {
            reduce_uniform_lanes(
                partial.as_ptr().cast(),
                blocks as u32,
                2,
                1,
                ptr::null_mut(),
                tile.as_mut_ptr().cast(),
                d.stream.as_raw(),
            )
        })
        .map_err(|_| "terminal GKR message reduction")?;
        cuda_check(unsafe {
            terminal_add_pair_cuda(
                total.as_mut_ptr().cast(),
                tile.as_ptr().cast(),
                (&weight as *const E).cast(),
                d.stream.as_raw(),
            )
        })
        .map_err(|_| "terminal GKR accumulate message")
    }

    fn finish(self, d: &Device<'_>, mut constant: [E; 2]) -> Result<[E; 2], &'static str> {
        if let Some((sum, _)) = self.sum {
            for (value, x) in constant.iter_mut().zip(d.download(&sum)?) {
                *value += x;
            }
        }
        Ok(constant)
    }
}

impl Device<'_> {
    fn enqueue_descriptors<T: Copy>(
        &self,
        values: &[T],
    ) -> Result<DeviceAllocation<T>, &'static str> {
        let output = self.alloc(values.len())?;
        let mut pending = self.uploads.borrow_mut();
        pending
            .get_or_insert_with(|| PinnedSlabPool::new(self.host, self.stream, self.pool))
            .upload(&output, values)?;
        Ok(output)
    }

    fn finish_uploads(&self) -> Result<(), &'static str> {
        if let Some(upload) = self.uploads.borrow_mut().take() {
            upload.finish()?;
        }
        Ok(())
    }

    #[track_caller]
    fn alloc<T: Copy>(&self, n: usize) -> Result<DeviceAllocation<T>, &'static str> {
        let caller = std::panic::Location::caller();
        DeviceAllocation::alloc_async_from_pool(n, self.stream.clone(), self.pool)
            .map_err(|error| {
                tracing::debug!(target: "zkdtvm::diagnostics","ZKDTVM_CUDA_GKR_ALLOCATION line={} requested_bytes={} phase_bytes={} usage={:?} available={:?} error={error}",
                    caller.line(), n * size_of::<T>(), self.bytes, self.pool.usage(), self.pool.available_bytes());
                "terminal GKR device allocation"
            })
    }

    fn upload_slice<T: Copy>(&self, v: &[T]) -> Result<DeviceAllocation<T>, &'static str> {
        DeviceAllocation::from_host_staged(v, self.stream, self.pool)
            .map_err(|_| "terminal GKR slice upload")
    }

    fn download<T: cuda_kernels::cudart::allocation::DevicePlain>(
        &self,
        v: &DeviceAllocation<T>,
    ) -> Result<Vec<T>, &'static str> {
        v.to_host_vec_on(self.stream).map_err(|_| "terminal GKR tile download")
    }

    // Paired windows start at a multiple of their own size. Their low EQ
    // bits are identical on every tile; the high bits supply a scalar.
    fn for_pairs<const N: usize>(
        &self,
        input: &dyn Rows<N>,
        op: impl FnMut(usize, usize, Option<[E; N]>) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        self.for_windows(input, 2, op)
    }

    fn for_windows<const N: usize>(
        &self,
        input: &dyn Rows<N>,
        align: usize,
        op: impl FnMut(usize, usize, Option<[E; N]>) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        self.for_span(input, 0..input.height(), align, op)
    }

    fn for_span<const N: usize>(
        &self,
        input: &dyn Rows<N>,
        range: Range<usize>,
        align: usize,
        mut op: impl FnMut(usize, usize, Option<[E; N]>) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        let available = self.window_capacity()?;
        let mut at = range.start;
        while at < range.end {
            let (len, repeated) = self.next_window(input, at, range.end, align, available)?;
            op(at, len, repeated)?;
            at += len;
        }
        Ok(())
    }

    fn window_capacity(&self) -> Result<usize, &'static str> {
        self.pool.available_bytes().map_err(|_| "terminal GKR window capacity")
    }

    fn next_window<const N: usize>(
        &self,
        input: &dyn Rows<N>,
        at: usize,
        end: usize,
        align: usize,
        available: usize,
    ) -> Result<(usize, Option<[E; N]>), &'static str> {
        if let Some((last, value)) = input.constant(at) {
            let len = (last.min(end) - at) & !(align - 1);
            if len != 0 {
                return Ok((len, Some(value)));
            }
        }
        let capacity = available.min(self.bytes).saturating_sub(16 << 10);
        // Full host staging, next generation, EQ and reduction space.
        // Resident spans only contribute their descriptors to staging.
        let per_row = 2 * size_of::<[E; N]>() + size_of::<E>();
        let cap = self.rows.min(capacity / per_row).min(end - at);
        if cap < align {
            return Err("terminal GKR window cannot fit the live pair");
        }
        let mut len = 1 << cap.ilog2().min(at.trailing_zeros());
        while len >= align && len * per_row + input.descriptor_bytes(at..at + len) > capacity {
            len /= 2;
        }
        if len < align {
            return Err("terminal GKR window cannot fit its descriptors");
        }
        Ok((len, None))
    }

    fn place<const N: usize>(
        &self,
        v: DeviceAllocation<[E; N]>,
        available: &mut usize,
    ) -> Result<Values<N>, &'static str> {
        let bytes = v.byte_len();
        let remaining = available.saturating_sub(bytes);
        // Keep useful spans only while the next work window and descendants
        // have room. Pool headroom already excludes every retained level.
        let scratch = (self.rows * size_of::<[E; N]>()).min(self.bytes / 2);
        if (bytes * 2).max(scratch) <= remaining.min(self.bytes) {
            *available = remaining;
            return Ok(Values::Device(Arc::new(v), 0));
        }
        let lease = self
            .host
            .reserve(bytes, "terminal GKR host generation")
            .map_err(|_| "terminal GKR generation exceeds host budget")?;
        self.parked.set(self.parked.get() + bytes);
        Ok(Values::Host(Arc::new(HostRows { rows: self.download(&v)?, _lease: lease }), 0))
    }

    fn parents<const N: usize>(
        &self,
        rows: &dyn Rows<N>,
        available: &mut usize,
    ) -> Result<Plane<2>, &'static str> {
        let mut next = Plane::new();
        self.append_parents(rows, 0..rows.height(), &mut next, available)?;
        Ok(next)
    }

    fn merge_rows<const N: usize>(
        &self,
        rows: &dyn Rows<N>,
        range: Range<usize>,
    ) -> Result<DeviceAllocation<[E; 2]>, &'static str> {
        let output = self.alloc::<[E; 2]>(range.len() / 2)?;
        rows.window(range, self, &mut |input| {
            cuda_check(unsafe {
                terminal_merge_rows_cuda(
                    (&input as *const Window).cast(),
                    output.as_mut_ptr().cast(),
                    output.len() as u32,
                    self.stream.as_raw(),
                )
            })
            .map_err(|_| "terminal GKR merge")
        })?;
        self.merges.set(self.merges.get() + 1);
        Ok(output)
    }

    fn append_parents<const N: usize>(
        &self,
        rows: &dyn Rows<N>,
        range: Range<usize>,
        next: &mut Plane<2>,
        available: &mut usize,
    ) -> Result<(), &'static str> {
        let mut at = range.start;
        let mut pieces = Vec::new();
        let mut spans = Vec::new();
        while at < range.end {
            let capacity = (*available).min(self.bytes).saturating_sub(16 << 10);
            let per_row = 2 * size_of::<[E; N]>() + size_of::<E>();
            let mut active = 0;
            let mut input = at..at;
            while at < range.end && pieces.len() < PARENT_BATCH_SPANS {
                let (len, repeated) = self.next_parent_window(rows, at, range.end, *available)?;
                if let Some(v) = repeated {
                    pieces.push((len / 2, Some(merge_fraction([v[0], v[1]], [v[0], v[1]]))));
                } else {
                    if active == 0 {
                        input.start = at;
                    }
                    if active != 0
                        && (!rows.supports_sparse_parent_window()
                            || active + len > PARENT_BATCH_ROWS
                            || (active + len) * per_row
                                + rows.descriptor_bytes(input.start..at + len)
                                > capacity)
                    {
                        break;
                    }
                    active += len;
                    input.end = at + len;
                    spans.push(GkrParentSpan {
                        end: (active / 2) as u32,
                        first_pair: ((at - input.start) / 2) as u32,
                    });
                    pieces.push((len / 2, None));
                }
                at += len;
            }
            let merged = match spans.len() {
                0 => None,
                1 => Some(self.merge_rows(rows, input)?),
                _ => {
                    let output = self.alloc::<[E; 2]>(active / 2)?;
                    let table = self.enqueue_descriptors(&spans)?;
                    rows.window(input, self, &mut |input| {
                        cuda_check(unsafe {
                            terminal_merge_parent_spans_cuda(
                                (&input as *const Window).cast(),
                                table.as_ptr(),
                                spans.len() as u32,
                                output.as_mut_ptr().cast(),
                                output.len() as u32,
                                self.stream.as_raw(),
                            )
                        })
                        .map_err(|_| "terminal GKR merge parent spans")
                    })?;
                    self.merges.set(self.merges.get() + 1);
                    Some(output)
                }
            }
            .map(|output| self.place(output, available))
            .transpose()?;
            let mut offset = 0;
            for (len, repeated) in pieces.drain(..) {
                let value = if let Some(row) = repeated {
                    Values::Constant(row)
                } else {
                    let value = merged.as_ref().unwrap().slice(offset);
                    offset += len;
                    value
                };
                next.push(len, value, self.host)?;
            }
            spans.clear();
        }
        Ok(())
    }

    fn next_parent_window<const N: usize>(
        &self,
        input: &dyn Rows<N>,
        start: usize,
        end: usize,
        available: usize,
    ) -> Result<(usize, Option<[E; N]>), &'static str> {
        // Keep large constant runs compressed. Short runs can share a tile
        // with their neighbors instead of splitting a single merge block.
        if let Some((last, value)) = input.constant(start) {
            let len = (last.min(end) - start) & !1;
            if len >= 2 * BLOCK || len == end - start {
                return Ok((len, Some(value)));
            }
        }
        // Unlike sumcheck windows, a merge has no EQ suffix. Any even
        // interval can share one launch, including non-dyadic live prefixes.
        let capacity = available.min(self.bytes).saturating_sub(16 << 10);
        let per_row = 2 * size_of::<[E; N]>() + size_of::<E>();
        let limit = start + self.rows.min(capacity / per_row).min(end - start);
        let tile_end = input.parent_tile_end(start, limit).max(start + 2).min(limit);
        let mut len = (tile_end - start) & !1;
        while len >= 2 && len * per_row + input.descriptor_bytes(start..start + len) > capacity {
            len = (len / 2) & !1;
        }
        if len < 2 {
            return Err("terminal GKR parent window cannot fit a pair");
        }
        Ok((len, None))
    }

    fn message(
        &self,
        rows: &dyn Rows<4>,
        prefix: &[E],
        z: E,
        weights: [E; 2],
    ) -> Result<[E; 2], &'static str> {
        let mut total = [E::zero(); 2];
        let mut sum = RoundSum::default();
        let args = [z, weights[0], weights[1]];
        self.for_pairs(rows, |at, len, repeated| {
            if let Some(v) = repeated {
                let mass = prefix_mass(prefix, (at + len) / 2) - prefix_mass(prefix, at / 2);
                total[0] += mass * relation(&v, &weights);
                return Ok(());
            }
            let n = len / 2;
            let bits = n.ilog2() as usize;
            let (high, suffix) = prefix.split_at(prefix.len() - bits);
            let scale = prefix_weight(high, at / len);
            let eq = sum.eq(self, suffix, n)?;
            let blocks = n.div_ceil(BLOCK);
            let partial = self.alloc::<E>(2 * blocks)?;
            unsafe {
                rows.window(at..at + len, self, &mut |input| {
                    cuda_check(terminal_gkr_message_cuda(
                        (&input as *const Window).cast(),
                        eq.as_ptr().cast(),
                        partial.as_mut_ptr().cast(),
                        n as u32,
                        args.as_ptr().cast(),
                        self.stream.as_raw(),
                    ))
                    .map_err(|_| "terminal GKR round message")
                })?;
            }
            sum.accumulate(self, partial, blocks, scale)
        })?;
        sum.finish(self, total)
    }

    fn fold(
        &self,
        rows: &mut dyn Rows<4>,
        r: E,
        next_message: Option<(&[E], E, [E; 2])>,
    ) -> Result<(Plane<4>, [E; 2]), &'static str> {
        let mut next = Plane::new();
        let mut total = [E::zero(); 2];
        let mut sum = RoundSum::default();
        let mut at = 0;
        let mut available = self.window_capacity()?;
        while at < rows.height() {
            let (len, repeated) = self.next_window(
                rows,
                at,
                rows.height(),
                if next_message.is_some() { 4 } else { 2 },
                available,
            )?;
            let value = if let Some(v) = repeated {
                if let Some((prefix, _, weights)) = next_message {
                    let mass = prefix_mass(prefix, (at + len) / 4) - prefix_mass(prefix, at / 4);
                    total[0] += mass * relation(&v, &weights);
                }
                Values::Constant(v)
            } else {
                let output = self.alloc::<[E; 4]>(len / 2)?;
                let message = if let Some((prefix, z, weights)) = next_message {
                    let pairs = len / 4;
                    let bits = pairs.ilog2() as usize;
                    let (high, suffix) = prefix.split_at(prefix.len() - bits);
                    let eq = sum.eq(self, suffix, pairs)?;
                    let blocks = pairs.div_ceil(BLOCK);
                    let partial = self.alloc::<E>(2 * blocks)?;
                    Some((prefix_weight(high, at / len), z, weights, eq, partial, blocks))
                } else {
                    None
                };
                rows.window(at..at + len, self, &mut |input| {
                    let (eq, sums, args) = match &message {
                        Some((_, z, w, eq, sums, _)) => {
                            (eq.as_ptr().cast(), sums.as_mut_ptr().cast(), [*z, w[0], w[1]])
                        }
                        _ => (ptr::null(), ptr::null_mut(), [E::zero(); 3]),
                    };
                    let status = unsafe {
                        terminal_gkr_fold_cuda(
                            (&input as *const Window).cast(),
                            output.as_mut_ptr().cast(),
                            (len / 2) as u32,
                            (&r as *const E).cast(),
                            eq,
                            sums,
                            args.as_ptr().cast(),
                            self.stream.as_raw(),
                        )
                    };
                    cuda_check(status).map_err(|_| "terminal GKR fold")
                })?;
                if let Some((scale, _, _, _, partial, blocks)) = message {
                    sum.accumulate(self, partial, blocks, scale)?;
                }
                let retired = rows.retire_before(at + len);
                available += retired;
                self.retired.set(self.retired.get() + retired);
                self.place(output, &mut available)?
            };
            next.push(len / 2, value, self.host)?;
            at += len;
        }
        Ok((next, sum.finish(self, total)?))
    }

    fn layer(
        &self,
        raw: impl Rows<4>,
        sequence: &ProverLayers<E>,
        transcript: &mut impl SumcheckTranscript<E>,
        retire_raw: impl FnOnce(),
    ) -> Result<(Layer<E>, Vec<E>), &'static str> {
        let point = &sequence.point;
        let mut running = sequence.claim();
        let mut scale = E::one();
        let mut rounds = Vec::with_capacity(point.len());
        let mut next_point = Vec::with_capacity(point.len());
        let mut input = Some(raw);
        let mut retire = Some(retire_raw);
        let mut folded: Option<Plane<4>> = None;
        let mut pending = None;
        for (left, &z) in point.iter().enumerate().rev() {
            let rows: &mut dyn Rows<4> = match &mut folded {
                Some(plane) => plane,
                None => input.as_mut().unwrap(),
            };
            let sums = match pending.take() {
                Some(sums) => sums,
                None => self.message(rows, &point[..left], z, sequence.weights)?,
            };
            let message = seal_round(sums, z, scale, running);
            let r = message.bind_seal(z, &mut running, transcript);
            let next = left.checked_sub(1).map(|i| (&point[..i], point[i], sequence.weights));
            let (output, sums) = self.fold(rows, r, next)?;
            folded = Some(output);
            pending = Some(sums);
            if let Some(callback) = retire.take() {
                drop(input.take());
                callback();
            }
            scale = seal_scale(scale, z, r);
            rounds.push(message);
            next_point.push(r);
        }
        let values = match &folded {
            Some(plane) => plane.at(0, self)?,
            None => input.as_ref().unwrap().at(0, self)?,
        };
        if let Some(callback) = retire.take() {
            drop(input.take());
            callback();
        }
        next_point.reverse();
        debug_assert_eq!(
            running,
            eq(point, &next_point) * relation(&values, &sequence.weights),
            "terminal GKR layer endpoint mismatch"
        );
        Ok((Layer { rounds, children: values }, next_point))
    }
}

fn repair_dictionaries(
    device: &Device<'_>,
    source: &mut impl LeafWindows,
    leaf: &mut LeafRows,
) -> Result<(), &'static str> {
    if leaf.2.is_none() {
        return Ok(());
    }
    let (mut run, mut start) = (0, 0);
    let mut windows = Vec::new();
    let mut locations = Vec::new();
    let mut parked = Vec::new();
    let mut words = 0usize;
    for (slot, (end, data)) in leaf.0.items.iter_mut().enumerate() {
        while start >= source.runs()[run].start + source.runs()[run].len {
            run += 1;
        }
        let len = *end - start;
        let offset = start - source.runs()[run].start;
        start = *end;
        match data {
            Leaves::Device(data) => {
                if let Some((codes, _)) = &data.codes {
                    windows.push(GkrAddressWindow {
                        codes: codes.as_ptr(),
                        len: len as u32,
                        mask_offset: words as u32,
                    });
                    locations.push((slot, run, offset));
                    words += len.div_ceil(32);
                }
            }
            Leaves::Typed(data, lease) => {
                let owned = data.owned_bytes();
                let Denominators::Indexed { addresses, dictionary, .. } = &mut data.denominators
                else {
                    continue;
                };
                let rows = addresses
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &c)| (c == u32::MAX).then_some(i as u32))
                    .collect::<Vec<_>>();
                if rows.is_empty() {
                    continue;
                }
                lease
                    .resize_payload(owned + rows.len() * size_of::<E>())
                    .map_err(|_| "terminal GKR leaf accounting")?;
                let indices = device.enqueue_descriptors(&rows)?;
                let values = source.exact_exceptions(run, offset, &rows, &indices)?;
                for (rank, row) in rows.into_iter().enumerate() {
                    addresses[row as usize] = (dictionary.len() + rank) as u32;
                }
                parked.push((slot, values));
            }
            Leaves::Constant(_) => {}
        }
    }
    // Device windows return one bit per row. Already parked windows know their
    // missing rows on the host, so their exact values share the same readback.
    let fields_per_ext = size_of::<E>() / size_of::<u32>();
    let mask_words = words;
    words += parked.iter().map(|(_, v)| v.len() * fields_per_ext).sum::<usize>();
    if words == 0 {
        return Ok(());
    }
    let _host = device
        .host
        .reserve(words * size_of::<u32>(), "terminal GKR dictionary readback")
        .map_err(|_| "terminal GKR dictionary readback capacity")?;
    let result = device.alloc::<u32>(words)?;
    if !windows.is_empty() {
        let input = device.enqueue_descriptors(&windows)?;
        cuda_check(unsafe {
            terminal_gkr_find_misses_cuda(
                input.as_ptr(),
                windows.len() as u32,
                result.as_mut_ptr(),
                device.stream.as_raw(),
            )
        })
        .map_err(|_| "terminal GKR dictionary miss scan")?;
    }
    let mut offset = mask_words;
    for (_, values) in &parked {
        cuda_check(unsafe {
            cudaMemcpyAsync(
                result.as_mut_ptr().add(offset).cast(),
                values.as_ptr().cast(),
                values.byte_len(),
                cudaMemcpyKind_cudaMemcpyDeviceToDevice,
                device.stream.as_raw(),
            )
        })
        .map_err(|_| "terminal GKR literal readback staging")?;
        offset += values.len() * fields_per_ext;
    }
    let result = device.download(&result)?;
    let mut repaired = parked.len();
    let mut offset = mask_words;
    for (slot, values) in parked {
        let Leaves::Typed(data, lease) = &mut leaf.0.items[slot].1 else { unreachable!() };
        let Denominators::Indexed { exceptions, .. } = &mut data.denominators else {
            unreachable!()
        };
        exceptions.resize(values.len(), E::zero());
        // The packed section is a byte-for-byte copy of a typed E device allocation.
        unsafe {
            ptr::copy_nonoverlapping(
                result.as_ptr().add(offset).cast::<u8>(),
                exceptions.as_mut_ptr().cast(),
                values.byte_len(),
            );
        }
        offset += values.len() * fields_per_ext;
        lease.shrink(data.owned_bytes()).map_err(|_| "terminal GKR leaf accounting")?;
    }
    for ((slot, run, offset), window) in locations.into_iter().zip(windows) {
        let first = window.mask_offset as usize;
        let mut rows = Vec::<u32>::new();
        for (i, &bits) in
            result[first..first + (window.len as usize).div_ceil(32)].iter().enumerate()
        {
            let mut bits = bits;
            while bits != 0 {
                rows.push(32 * i as u32 + bits.trailing_zeros());
                bits &= bits - 1;
            }
        }
        if rows.is_empty() {
            continue;
        }
        let Leaves::Device(data) = &mut leaf.0.items[slot].1 else { unreachable!() };
        let (codes, dictionary) = data.codes.as_ref().unwrap();
        let indices = device.enqueue_descriptors(&rows)?;
        cuda_check(unsafe {
            gkr_patch_addresses_cuda(
                codes.as_mut_ptr(),
                indices.as_ptr(),
                rows.len() as u32,
                dictionary.host.len() as u32,
                device.stream.as_raw(),
            )
        })
        .map_err(|_| "terminal GKR sparse directory")?;
        data.literals = Some(source.exact_exceptions(run, offset, &rows, &indices)?);
        repaired += 1;
    }
    if repaired != 0 && prover_core::diag_enabled() {
        tracing::debug!(target: "zkdtvm::diagnostics","ZKDTVM_CUDA_GKR_DICTIONARY_MISS repaired_windows={repaired} readback_batches=1");
    }
    Ok(())
}
pub(crate) trait LeafWindows {
    fn runs(&self) -> &[LeafRun<E>];
    fn dictionary(&self) -> Option<&Arc<DeviceDictionary>> {
        None
    }
    fn read(
        &mut self,
        run: usize,
        offset: usize,
        limit: usize,
        available: usize,
    ) -> Result<LeafBatch, &'static str>;
    fn flush_reads(&mut self) -> Result<(), &'static str> {
        Ok(())
    }
    fn finish_reads(&mut self) -> Result<(), &'static str>;
    fn exact_exceptions(
        &mut self,
        _run: usize,
        _offset: usize,
        _rows: &[u32],
        _indices: &DeviceAllocation<u32>,
    ) -> Result<DeviceAllocation<E>, &'static str> {
        unreachable!()
    }
    fn retire(&mut self);
}

pub(crate) fn prove(
    depth: usize,
    source: &mut impl LeafWindows,
    host: &Arc<WorkingSet>,
    device_workspace: usize,
    stream: &Arc<CudaStream>,
    pool: &CudaMemPool,
    transcript: &mut impl SumcheckTranscript<E>,
) -> Result<(GkrProof<E>, InputClaim<E>), &'static str> {
    let started = Instant::now();
    let fixed = 16 << 10;
    let per_row = 24 * size_of::<E>();
    let fit = device_workspace.saturating_sub(fixed) / per_row;
    if fit < 2 {
        return Err("terminal GKR device workspace cannot fit a pair");
    }
    let rows = 1 << fit.min(1 << depth).ilog2();
    let device = Device {
        host,
        stream,
        pool,
        rows,
        bytes: device_workspace,
        retired: Cell::new(0),
        parked: Cell::new(0),
        merges: Cell::new(0),
        uploads: RefCell::new(None),
    };
    let mut leaf = LeafRows(Slots::new(), 1 << depth, source.dictionary().cloned());
    let mut first = Plane::new();
    // The dense fraction pyramid is two first generations in size. Literal
    // denominator pairs take about another first generation. Rebuild only
    // when that simultaneous-storage estimate exceeds the phase workspace.
    let dense_rows =
        source.runs().iter().filter(|run| run.constant.is_none()).map(|run| run.len).sum::<usize>();
    let first_bytes = dense_rows.div_ceil(2) * size_of::<[E; 2]>();
    let rebuild = depth >= 2 && 3 * first_bytes > device_workspace;
    let mut available = device_workspace;
    for i in 0..source.runs().len() {
        let run = source.runs()[i].clone();
        if let Some(v) = run.constant {
            let end = run.start + run.len;
            leaf.0.push((end, Leaves::Constant(v)), host)?;
            continue;
        }
        let mut start = 0;
        while start < run.len {
            let batch = source.read(i, start, (run.len - start).min(rows), available)?;
            let (len, leaves) = match batch {
                #[cfg(test)]
                LeafBatch::Host(len, data) => {
                    let lease = host
                        .reserve(data.owned_bytes(), "terminal GKR literal exceptions")
                        .map_err(|_| "terminal GKR leaf accounting")?;
                    (len, Leaves::Typed(data, lease))
                }
                LeafBatch::Device(data) => (data.len, Leaves::Device(data)),
            };
            start += len;
            let end = run.start + start;
            let device_bytes = match &leaves {
                Leaves::Device(data) => data.bytes(),
                _ => 0,
            };
            available -= device_bytes;
            leaf.0.push((end, leaves), host)?;
            let park = depth != 0 && device_bytes != 0 && available < device_workspace / 2;
            if park {
                source.flush_reads()?;
                let last = &mut leaf.0.items.last_mut().unwrap().1;
                let Leaves::Device(data) = last else { unreachable!() };
                let lease = host
                    .reserve(2 * device_bytes, "terminal GKR parked typed leaves")
                    .map_err(|_| "terminal GKR typed leaves exceed host budget")?;
                let data = data.park(stream)?;
                lease
                    .shrink(data.owned_bytes())
                    .map_err(|_| "terminal GKR parked leaf accounting")?;
                *last = Leaves::Typed(data, lease);
                available += device_bytes;
            }
        }
    }
    source.flush_reads()?;
    repair_dictionaries(&device, source, &mut leaf)?;
    source.finish_reads()?;
    stream.synchronize().map_err(|_| "terminal GKR leaf producer retirement")?;
    available =
        pool.available_bytes().map_err(|_| "terminal GKR tree capacity")?.min(device_workspace);
    if rebuild {
        device.append_parents(
            &LeafParents(&leaf),
            0..1 << (depth - 1),
            &mut first,
            &mut available,
        )?;
    } else if depth != 0 {
        device.append_parents(&leaf, 0..1 << depth, &mut first, &mut available)?;
    }
    let first_merges = device.merges.get();
    let leaves_done = Instant::now();
    let mut tree = Vec::with_capacity(depth);
    let root = if depth == 0 {
        leaf.at(0, &device)?
    } else {
        tree.push(first);
        while tree.last().unwrap().height() > 1 {
            tree.push(device.parents(tree.last().unwrap(), &mut available)?);
        }
        tree.pop().unwrap().at(0, &device)?
    };
    let upper_merges = device.merges.get() - first_merges;
    let mut sequence = ProverLayers::new(root, depth, transcript)?;
    let tree_done = Instant::now();
    while let Some(plane) = tree.pop() {
        let (layer, point) = device.layer(Pairs(plane), &sequence, transcript, || {})?;
        sequence.advance(layer, point, transcript);
    }
    if rebuild {
        let (layer, point) =
            device.layer(Pairs(LeafParents(&leaf)), &sequence, transcript, || {})?;
        sequence.advance(layer, point, transcript);
        if prover_core::diag_enabled() {
            tracing::debug!(target: "zkdtvm::diagnostics","ZKDTVM_CUDA_GKR_REBUILT depth={depth} first_bytes={first_bytes} workspace={device_workspace}");
        }
    }
    let upper_done = Instant::now();
    let rebuild_merges = device.merges.get() - first_merges - upper_merges;
    if depth != 0 {
        let (layer, point) =
            device.layer(Pairs(leaf), &sequence, transcript, || source.retire())?;
        sequence.advance(layer, point, transcript);
    } else {
        drop(leaf);
        source.retire();
    }
    device.finish_uploads()?;
    if prover_core::diag_enabled() {
        tracing::debug!(target: "zkdtvm::diagnostics",
            "ZKDTVM_CUDA_GKR_GENERATIONS retired_device_bytes={} parked_generation_bytes={}",
            device.retired.get(),
            device.parked.get()
        );
        tracing::debug!(target: "zkdtvm::diagnostics","ZKDTVM_CUDA_GKR_PARENT_WINDOWS first={first_merges} upper={upper_merges} rebuild_descent={rebuild_merges} rebuilt={rebuild}");
        tracing::debug!(target: "zkdtvm::diagnostics","ZKDTVM_CUDA_GKR_PHASES depth={} leaf_parent_ms={} upper_tree_ms={} upper_descent_ms={} bottom_descent_ms={}",
            depth, leaves_done.duration_since(started).as_millis(), tree_done.duration_since(leaves_done).as_millis(),
            upper_done.duration_since(tree_done).as_millis(), upper_done.elapsed().as_millis());
    }
    Ok(sequence.finish())
}

#[cfg(test)]
mod tests {
    use super::*;
    use prover_core::{
        engine::gkr::{self, Denominators, LeafRun, Multiplicity},
        protocol::{staged::ProtocolDriver, SealSuite},
    };

    struct Source(Vec<LeafRun<E>>);
    impl LeafWindows for Source {
        fn runs(&self) -> &[LeafRun<E>] {
            &self.0
        }

        fn read(
            &mut self,
            run: usize,
            offset: usize,
            len: usize,
            _: usize,
        ) -> Result<LeafBatch, &'static str> {
            let rows = self.0[run].start + offset..self.0[run].start + offset + len;
            Ok(LeafBatch::Host(
                len,
                LeafBlock {
                    multiplicity: Multiplicity::Extension(
                        rows.clone()
                            .map(|r| {
                                let v = E::from_canonical_usize(1 + r / 2);
                                if r & 1 == 0 {
                                    v
                                } else {
                                    -v
                                }
                            })
                            .collect(),
                    ),
                    denominators: Denominators::Literal(
                        rows.map(|r| E::from_canonical_usize(r / 2 + 9)).collect(),
                    ),
                },
            ))
        }

        fn finish_reads(&mut self) -> Result<(), &'static str> {
            Ok(())
        }
        fn retire(&mut self) {}
    }

    #[test]
    fn tiled_seal_gkr_verifies() {
        let stream = Arc::new(CudaStream::new().unwrap());
        let pool = CudaMemPool::create_perf().unwrap();
        let host = WorkingSet::new(8 << 20);
        let depth = 10;
        let make = || {
            Source(vec![
                LeafRun { start: 0, len: 310, constant: None },
                LeafRun { start: 310, len: 714, constant: Some([E::zero(), E::two()]) },
            ])
        };
        let s = SealSuite::seal();
        let mut seal = ProtocolDriver::new(&s);
        let (p, endpoint) =
            prove(depth, &mut make(), &host, 48 << 10, &stream, &pool, &mut seal).unwrap();
        let expected = gkr::verify_seal(depth, &p, &mut ProtocolDriver::new(&s)).unwrap();
        assert_eq!(
            (endpoint.point, endpoint.weights, endpoint.claim),
            (expected.point, expected.weights, expected.claim)
        );
    }
}

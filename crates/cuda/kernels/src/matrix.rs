//! Device matrix owners and views shared by PCS commitment and the CUDA backend.
//!
//! DeviceAllocation<T> owns its device buffer and, for asynchronous allocations,
//! retains an Arc<CudaStream> and an optional allocator lifetime token.
//! DeviceCompressedMatrixRef_ is a repr(C) view with u32 dimensions/counts,
//! a device pointer and a bool flag, matching cuda/matrix.cuh for kernel input.
use std::{ffi::c_void, mem::size_of, sync::Arc};

use crate::cudart::{allocation::DeviceAllocation, memory_pool::CudaMemPool, stream::CudaStream};
use p3_field::Field;
use p3_matrix::{
    compressed::{padding_row_to_base_vec, CompressedMatrix, PaddingRow},
    Matrix,
};
use p3_util::log2_strict_usize;
use prover_core::engine::raw::{plane_bytes, plane_start, PackedBytes};

/// Host transfer capacity, independent of resident logical work and CUDA workers.
use prover_core::protocol::staged::AIR_TRANSFER_ROWS;
// Native packed-column ABI: u64 offset, u32 byte width, u32 kind.
use prover_core::protocol::staged::PACKED_COLUMN_FORMAT_BYTES;

/// Read-only kernel descriptor. The typed view borrows the allocation owner;
/// row origins and padding describe logical reads independently of its pitch.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct MatrixRead {
    pub ptr: *const c_void,
    pub stride: u32,
    pub row_origin: u32,
    pub active_rows: u32,
    pub packed: *const c_void,
}
#[derive(Clone, Copy)]
pub struct MatrixView<'a, T: Field> {
    pub raw: MatrixRead,
    _borrow: std::marker::PhantomData<&'a T>,
}
impl<'a, T: Field> MatrixView<'a, T> {
    pub fn new(matrix: &'a DeviceCompressedMatrixConcrete<T>) -> Self {
        Self {
            raw: MatrixRead {
                ptr: matrix.values.as_ptr().cast(),
                stride: matrix.gpu_mem_height as u32,
                row_origin: 0,
                active_rows: matrix.truly_height as u32,
                packed: std::ptr::null(),
            },
            _borrow: std::marker::PhantomData,
        }
    }
    fn window(mut self, start: usize) -> Self {
        self.raw.row_origin += start as u32;
        self
    }
}

pub struct MatrixWrite<'a, T: Field> {
    pub ptr: *mut T,
    pub stride: usize,
    _borrow: std::marker::PhantomData<&'a mut T>,
}
impl<'a, T: Field> MatrixWrite<'a, T> {
    pub fn new(matrix: &'a mut DeviceCompressedMatrixConcrete<T>, start: usize) -> Self {
        Self {
            ptr: unsafe { matrix.values.as_mut_ptr().add(start) },
            stride: matrix.gpu_mem_height,
            _borrow: std::marker::PhantomData,
        }
    }
}

/// Immutable GPU-produced host columns, with a single retained padding row.
/// Native CPU matrices keep their row-major representation; `from_cpu` is the
/// explicit input adapter.
pub struct HostMatrix<T: Field> {
    pub values: Vec<T>,
    pub total_height: usize,
    pub rows: usize,
    pub width: usize,
    pub column_stride: usize,
}
impl<T: Field> HostMatrix<T> {
    pub fn from_cpu(m: &CompressedMatrix<T>) -> Self {
        let rows = m.main.height();
        let stride = rows + usize::from(rows < m.total_height);
        let values = (0..m.main.width)
            .flat_map(|column| (0..stride).map(move |row| m.get(row, column)))
            .collect();
        Self {
            values,
            total_height: m.total_height,
            rows,
            width: m.main.width,
            column_stride: stride,
        }
    }
    pub fn width(&self) -> usize {
        self.width
    }
    pub fn height(&self) -> usize {
        self.total_height
    }
    pub fn stored_height(&self) -> usize {
        self.rows
    }
    pub fn dimensions(&self) -> p3_matrix::Dimensions {
        p3_matrix::Dimensions { width: self.width, height: self.total_height }
    }
}

/// Integer witness planes certified by their native producer. Four-byte planes
/// retain the field representation; narrow planes contain canonical integers.
pub enum PackedBacking {
    Device(DeviceAllocation<u8>),
    Host(PackedBytes),
}
pub struct PackedMatrix<T: Field> {
    pub backing: PackedBacking,
    pub total_height: usize,
    pub rows: usize,
    pub stride: usize,
    pub element_bytes: Vec<u8>,
    pub offsets: Vec<usize>,
    pub formats: DeviceAllocation<u8>,
    pub(crate) host_storage: Option<Arc<prover_core::engine::working_set::Lease>>,
    _field: std::marker::PhantomData<T>,
}
impl<T: Field> PackedMatrix<T> {
    pub fn from_native(
        raw: &prover_core::engine::raw::Packed<T>,
        stream: &Arc<CudaStream>,
        pool: &CudaMemPool,
    ) -> Self {
        let mut m = Self::new(
            PackedBacking::Host(raw.bytes.clone()),
            raw.height,
            raw.stored,
            raw.widths.clone(),
            stream,
            pool,
        );
        m.host_storage = raw.lease.clone();
        m
    }
    pub(crate) fn column_planes(element_bytes: &[u8], stride: usize) -> (Vec<usize>, usize) {
        let mut offset = 0usize;
        let starts = element_bytes
            .iter()
            .map(|&bytes| {
                let alignment = if bytes == 0 { 4 } else { (bytes as usize).min(4) };
                offset = offset.checked_add(alignment - 1).unwrap() & !(alignment - 1);
                let start = offset;
                offset = offset.checked_add(plane_bytes(bytes.into(), stride)).unwrap();
                start
            })
            .collect();
        (starts, offset)
    }

    pub fn new(
        backing: PackedBacking,
        total_height: usize,
        rows: usize,
        element_bytes: Vec<u8>,
        stream: &Arc<CudaStream>,
        pool: &CudaMemPool,
    ) -> Self {
        const {
            assert!(size_of::<T>() == 4 || size_of::<T>() == 20);
        }
        assert!(total_height.is_power_of_two() && rows <= total_height);
        let stride = rows.checked_add(1).expect("packed row count overflow");
        assert!(element_bytes.iter().all(|&bytes| {
            if size_of::<T>() == 4 {
                matches!(bytes, 0 | 1 | 2 | 4)
            } else {
                matches!(bytes, 4 | 20)
            }
        }));
        let (offsets, offset) = Self::column_planes(&element_bytes, stride);
        let len = match &backing {
            PackedBacking::Device(m) => m.len(),
            PackedBacking::Host(m) => m.len(),
        };
        assert_eq!(len, offset, "complete packed witness before publication");
        let descriptors = Self::format_descriptors(&offsets, &element_bytes);
        let formats =
            DeviceAllocation::alloc_async_from_pool(descriptors.len(), stream.clone(), pool)
                .unwrap();
        formats.copy_from_host_owned(descriptors).unwrap();
        Self {
            backing,
            total_height,
            rows,
            stride,
            element_bytes,
            offsets,
            formats,
            host_storage: None,
            _field: std::marker::PhantomData,
        }
    }
    fn format_descriptors(offsets: &[usize], element_bytes: &[u8]) -> Vec<u8> {
        let mut descriptors = Vec::with_capacity(element_bytes.len() * PACKED_COLUMN_FORMAT_BYTES);
        for (&offset, &bytes) in offsets.iter().zip(element_bytes) {
            descriptors.extend_from_slice(&(offset as u64).to_ne_bytes());
            descriptors.extend_from_slice(&(bytes as u32).to_ne_bytes());
            descriptors.extend_from_slice(&0u32.to_ne_bytes());
        }
        descriptors
    }
    pub fn device_view(&self) -> Option<MatrixView<'_, T>> {
        let PackedBacking::Device(values) = &self.backing else { return None };
        Some(MatrixView {
            raw: MatrixRead {
                ptr: values.as_ptr().cast(),
                stride: self.stride as u32,
                row_origin: 0,
                active_rows: self.rows as u32,
                packed: self.formats.as_ptr().cast(),
            },
            _borrow: std::marker::PhantomData,
        })
    }
    pub fn device_column(&self, column: usize) -> Option<*const u8> {
        match &self.backing {
            PackedBacking::Device(m) => Some(unsafe { m.as_ptr().add(self.offsets[column]) }),
            PackedBacking::Host(_) => None,
        }
    }
    pub fn row_window(
        &self,
        start: usize,
        rows: usize,
        padding: bool,
        stream: Arc<CudaStream>,
        pool: &CudaMemPool,
    ) -> DeviceCompressedMatrixConcrete<T> {
        assert!(start + rows <= self.total_height);
        let count = rows + usize::from(padding);
        let width = self.element_bytes.len();
        let output = DeviceCompressedMatrixConcrete {
            values: DeviceAllocation::alloc_async_from_pool(width * count, stream.clone(), pool)
                .unwrap(),
            log_n: rows.max(2).next_power_of_two().ilog2() as usize,
            num_poly: width,
            truly_height: rows,
            gpu_mem_height: count,
            no_pad: !padding,
        };
        if count == 0 {
            return output;
        }
        #[derive(Clone, Copy)]
        #[repr(C)]
        struct Column {
            ptr: *const u8,
            bytes: u32,
            kind: u32,
        }
        let upload;
        let columns = match &self.backing {
            PackedBacking::Device(m) => self
                .offsets
                .iter()
                .zip(&self.element_bytes)
                .map(|(&offset, &bytes)| Column {
                    ptr: unsafe { m.as_ptr().add(offset) },
                    bytes: bytes.into(),
                    kind: 0,
                })
                .collect::<Vec<_>>(),
            PackedBacking::Host(m) => {
                let mut tile = Vec::with_capacity(
                    count * self.element_bytes.iter().map(|&b| b as usize).sum::<usize>(),
                );
                let mut offsets = Vec::with_capacity(width);
                for (&offset, &bytes) in self.offsets.iter().zip(&self.element_bytes) {
                    let alignment = if bytes == 0 { 4 } else { (bytes as usize).min(4) };
                    tile.resize((tile.len() + alignment - 1) & !(alignment - 1), 0);
                    offsets.push(tile.len());
                    if bytes == 0 {
                        let first = start.min(self.rows);
                        let last = (start + count - 1).min(self.rows);
                        tile.extend_from_slice(
                            &m[offset + plane_start(0, first)..offset + plane_bytes(0, last + 1)],
                        );
                        continue;
                    }
                    for row in start..start + count {
                        let p = offset + row.min(self.rows) * bytes as usize;
                        tile.extend_from_slice(&m[p..p + bytes as usize]);
                    }
                }
                upload = DeviceAllocation::alloc_async_from_pool(tile.len(), stream.clone(), pool)
                    .unwrap();
                upload.copy_from_host_owned(tile).unwrap();
                offsets
                    .into_iter()
                    .zip(&self.element_bytes)
                    .map(|(offset, &bytes)| Column {
                        ptr: unsafe { upload.as_ptr().add(offset) },
                        bytes: bytes.into(),
                        kind: if bytes == 0 { (start.min(self.rows) % 32) as u32 } else { 0 },
                    })
                    .collect()
            }
        };
        let descriptors =
            DeviceAllocation::alloc_async_from_pool(columns.len(), stream.clone(), pool).unwrap();
        descriptors.copy_from_host_owned(columns).unwrap();
        unsafe {
            crate::cudart::error::cuda_check(stage_packed_rows(
                descriptors.as_ptr().cast(),
                width as u32,
                if matches!(self.backing, PackedBacking::Device(_)) { start as u32 } else { 0 },
                if matches!(self.backing, PackedBacking::Device(_)) {
                    self.rows as u32
                } else {
                    self.rows.saturating_sub(start).min(count) as u32
                },
                count as u32,
                output.values.as_mut_ptr().cast(),
                stream.as_raw(),
            ))
            .expect("CUDA matrix row staging launch");
        }
        output
    }
    pub fn to_cpu(&self, stream: &Arc<CudaStream>, pool: &CudaMemPool) -> CompressedMatrix<T>
    where
        T: crate::cudart::allocation::DevicePlain,
    {
        let width = self.element_bytes.len();
        let mut values = vec![T::zero(); self.rows * width];
        let mut padding = vec![T::zero(); width];
        for start in (0..self.rows.max(1)).step_by(AIR_TRANSFER_ROWS) {
            let rows = (self.rows - start).min(AIR_TRANSFER_ROWS);
            let last = start + rows == self.rows;
            let tile = self.row_window(
                start,
                rows,
                last && self.rows < self.total_height,
                stream.clone(),
                pool,
            );
            let columns = tile.values.to_host_vec_on(stream).unwrap();
            for c in 0..width {
                for r in 0..rows {
                    values[(start + r) * width + c] = columns[c * tile.gpu_mem_height + r];
                }
                if last && self.rows < self.total_height {
                    padding[c] = columns[c * tile.gpu_mem_height + rows];
                }
            }
        }
        CompressedMatrix::new(
            p3_matrix::dense::RowMajorMatrix::new(values, width),
            if self.rows == self.total_height {
                PaddingRow::None
            } else {
                PaddingRow::General(padding)
            },
            self.total_height,
        )
    }
}

/// Original or working polynomial storage. All GPU-produced host tables share
/// the same column backing through AIR windows, commitments and PCS queries.
pub enum MatrixStorage<T: Field> {
    Resident(DeviceCompressedMatrixConcrete<T>),
    Host(Arc<HostMatrix<T>>),
}
#[derive(Clone, Copy)]
pub enum MatrixSource<'a, T: Field> {
    Resident(&'a DeviceCompressedMatrixConcrete<T>),
    Host(&'a Arc<HostMatrix<T>>),
}
impl<'a, T: Field> From<&'a MatrixStorage<T>> for MatrixSource<'a, T> {
    fn from(m: &'a MatrixStorage<T>) -> Self {
        match m {
            MatrixStorage::Resident(m) => Self::Resident(m),
            MatrixStorage::Host(m) => Self::Host(m),
        }
    }
}
impl<'a, T: Field> From<&'a DeviceCompressedMatrixConcrete<T>> for MatrixSource<'a, T> {
    fn from(m: &'a DeviceCompressedMatrixConcrete<T>) -> Self {
        Self::Resident(m)
    }
}
impl<'a, T: Field> MatrixSource<'a, T> {
    pub fn device_view(self) -> Option<MatrixView<'a, T>> {
        match self {
            Self::Resident(m) => Some(MatrixView::new(m)),
            Self::Host(_) => None,
        }
    }
    pub fn resident(self) -> Option<&'a DeviceCompressedMatrixConcrete<T>> {
        match self {
            Self::Resident(m) => Some(m),
            Self::Host(_) => None,
        }
    }
    pub fn log_n(self) -> usize {
        match self {
            Self::Resident(m) => m.log_n,
            Self::Host(m) => log2_strict_usize(m.total_height),
        }
    }
    pub fn width(self) -> usize {
        match self {
            Self::Resident(m) => m.num_poly,
            Self::Host(m) => m.width,
        }
    }
    pub fn true_height(self) -> usize {
        match self {
            Self::Resident(m) => m.truly_height,
            Self::Host(m) => m.rows,
        }
    }
    /// Resident reads borrow their original columns. Only backed sources upload.
    pub fn read_window<'v>(
        self,
        start: usize,
        height: usize,
        staging: &'v mut Option<DeviceCompressedMatrixConcrete<T>>,
        stream: Arc<CudaStream>,
        pool: &CudaMemPool,
    ) -> MatrixView<'v, T>
    where
        'a: 'v,
    {
        if let Some(view) = self.device_view() {
            return view.window(start);
        }
        self.row_tile_into(start, height, staging, stream, pool);
        MatrixView::new(staging.as_ref().unwrap())
    }
    pub fn read_production_window<'v>(
        self,
        start: usize,
        rows: usize,
        padding_rows: usize,
        staging: &'v mut Option<DeviceCompressedMatrixConcrete<T>>,
        stream: Arc<CudaStream>,
        pool: &CudaMemPool,
    ) -> MatrixView<'v, T>
    where
        'a: 'v,
    {
        if let Some(view) = self.device_view() {
            return view.window(start);
        }
        *staging = Some(self.row_window(start, rows, padding_rows > 0, stream, pool));
        MatrixView::new(staging.as_ref().unwrap())
    }
    /// Reuse one bounded gather/upload allocation across message points and tiles.
    pub fn row_tile_into(
        self,
        start: usize,
        height: usize,
        destination: &mut Option<DeviceCompressedMatrixConcrete<T>>,
        stream: Arc<CudaStream>,
        pool: &CudaMemPool,
    ) {
        assert!(height.is_power_of_two() && start + height <= 1 << self.log_n());
        if matches!(self, Self::Host(m) if start + height > m.rows) {
            *destination = Some(self.row_tile(start, height, stream, pool));
            return;
        }
        let width = self.width();
        let capacity = width * height;
        if destination.as_ref().is_none_or(|m| m.values.len() < capacity) {
            *destination = Some(DeviceCompressedMatrixConcrete {
                values: DeviceAllocation::alloc_async_from_pool(capacity, stream.clone(), pool)
                    .unwrap(),
                ..Default::default()
            });
        }
        let m = destination.as_mut().unwrap();
        match self {
            Self::Host(host) => {
                upload_host_columns(host, start, height, &m.values, height, &stream)
            }
            Self::Resident(source) => unsafe {
                crate::cudart::error::cuda_check(stage_matrix_rows(
                    source.as_ref().into(),
                    start as u32,
                    height as u32,
                    m.values.as_mut_ptr().cast(),
                    size_of::<T>() as u32,
                    stream.as_raw(),
                ))
                .expect("CUDA matrix row staging launch");
            },
        }
        m.log_n = log2_strict_usize(height);
        m.num_poly = width;
        m.truly_height = height;
        m.gpu_mem_height = height;
        m.no_pad = true;
    }
    pub fn row_tile(
        self,
        start: usize,
        height: usize,
        stream: Arc<CudaStream>,
        pool: &CudaMemPool,
    ) -> DeviceCompressedMatrixConcrete<T> {
        assert!(height.is_power_of_two());
        let mut window = self.row_window(start, height, false, stream, pool);
        window.log_n = log2_strict_usize(height);
        window.no_pad = true;
        window
    }
    pub fn row_window(
        self,
        start: usize,
        rows: usize,
        padding: bool,
        stream: Arc<CudaStream>,
        pool: &CudaMemPool,
    ) -> DeviceCompressedMatrixConcrete<T> {
        assert!(start + rows <= 1 << self.log_n());
        if let Self::Resident(m) = self {
            return m.row_window(start, rows, padding, stream, pool);
        }
        let Self::Host(m) = self else { unreachable!() };
        let height = rows + usize::from(padding);
        let active = m.rows.saturating_sub(start).min(height);
        let repeated = active < height;
        let uploaded = active + usize::from(repeated);
        let values =
            DeviceAllocation::alloc_async_from_pool(m.width * uploaded, stream.clone(), pool)
                .unwrap();
        if uploaded > 0 && m.width > 0 {
            upload_host_columns(m, start.min(m.rows), uploaded, &values, uploaded, &stream);
        }
        let mut source = DeviceCompressedMatrixConcrete {
            values,
            log_n: rows.max(2).next_power_of_two().ilog2() as usize,
            num_poly: m.width,
            truly_height: active,
            gpu_mem_height: uploaded,
            no_pad: !repeated,
        };
        if !repeated {
            source.truly_height = rows;
            source.no_pad = !padding;
            return source;
        }
        source.row_window(0, rows, padding, stream, pool)
    }
}
/// Borrowing DMA retains the immutable host owner until completion, including
/// failed synchronization. The recovery owner decides whether it can be released.
fn upload_host_columns<T: Field>(
    host: &Arc<HostMatrix<T>>,
    start: usize,
    count: usize,
    output: &DeviceAllocation<T>,
    stride: usize,
    stream: &Arc<CudaStream>,
) {
    if count == 0 || host.width == 0 {
        return;
    }
    let mut retained = std::mem::ManuallyDrop::new(host.clone());
    let result = crate::cudart::error::cuda_check(unsafe {
        crate::cudart::binding::cudaMemcpy2DAsync(
            output.as_mut_ptr().cast(),
            stride * size_of::<T>(),
            host.values.as_ptr().add(start).cast(),
            host.column_stride * size_of::<T>(),
            count * size_of::<T>(),
            host.width,
            crate::cudart::binding::cudaMemcpyKind_cudaMemcpyHostToDevice,
            stream.as_raw(),
        )
    })
    .and_then(|()| stream.synchronize());
    let safe = result.is_ok() || output.confirm_failed_copy_on(stream);
    if safe {
        unsafe {
            std::mem::ManuallyDrop::drop(&mut retained);
        }
    }
    result.expect("host matrix pitched H2D completion");
}

impl<T: Field> MatrixStorage<T> {
    pub fn log_n(&self) -> usize {
        MatrixSource::from(self).log_n()
    }
    pub fn width(&self) -> usize {
        MatrixSource::from(self).width()
    }
    pub fn true_height(&self) -> usize {
        MatrixSource::from(self).true_height()
    }
    pub fn resident(&self) -> Option<&DeviceCompressedMatrixConcrete<T>> {
        MatrixSource::from(self).resident()
    }
}

/// Exclusive, sequential D2H destination; no element is read until every column
/// extent has been initialized by completed GPU copies.
pub struct HostMatrixBuilder<T: Field> {
    values: Vec<std::mem::MaybeUninit<T>>,
    height: usize,
    rows: usize,
    width: usize,
    stride: usize,
    written: usize,
}
impl<T: Field> HostMatrixBuilder<T> {
    pub fn new(height: usize, rows: usize, width: usize) -> Self {
        assert!(height.is_power_of_two() && rows <= height);
        let stride = rows + usize::from(rows < height);
        let mut values =
            Vec::with_capacity(stride.checked_mul(width).expect("host matrix size overflow"));
        values.resize_with(stride * width, std::mem::MaybeUninit::uninit);
        Self { values, height, rows, width, stride, written: 0 }
    }
    pub fn store(
        &mut self,
        tile: &DeviceCompressedMatrixConcrete<T>,
        start: usize,
        rows: usize,
        padding: bool,
        stream: &Arc<CudaStream>,
    ) {
        assert!(start == self.written && start + rows <= self.rows && tile.num_poly == self.width);
        let count = rows + usize::from(padding && self.rows < self.height);
        if count > 0 && self.width > 0 {
            let result = crate::cudart::error::cuda_check(unsafe {
                crate::cudart::binding::cudaMemcpy2DAsync(
                    self.values.as_mut_ptr().add(start).cast(),
                    self.stride * size_of::<T>(),
                    tile.values.as_ptr().cast(),
                    tile.gpu_mem_height * size_of::<T>(),
                    count * size_of::<T>(),
                    self.width,
                    crate::cudart::binding::cudaMemcpyKind_cudaMemcpyDeviceToHost,
                    stream.as_raw(),
                )
            })
            .and_then(|()| stream.synchronize());
            if result.is_err() {
                let safe = tile.values.confirm_failed_copy_on(stream);
                if !safe {
                    std::mem::forget(std::mem::take(&mut self.values));
                }
            }
            result.expect("host matrix pitched D2H completion");
        }
        self.written += rows;
        if padding && self.rows < self.height {
            self.written += 1;
        }
    }
    pub fn finish(self) -> MatrixStorage<T> {
        assert_eq!(self.written, self.stride, "complete host columns before publication");
        let mut values = std::mem::ManuallyDrop::new(self.values);
        let values = unsafe {
            Vec::from_raw_parts(values.as_mut_ptr().cast::<T>(), values.len(), values.capacity())
        };
        MatrixStorage::Host(Arc::new(HostMatrix {
            values,
            total_height: self.height,
            rows: self.rows,
            width: self.width,
            column_stride: self.stride,
        }))
    }
}

/// One destination owner for bounded GPU producers, independent of scratch and
/// source prefix coverage. Resident destinations never pass through host.
pub enum MatrixBuilder<T: Field> {
    Resident(DeviceCompressedMatrixConcrete<T>),
    Host(HostMatrixBuilder<T>),
}
impl<T: Field> MatrixBuilder<T> {
    pub fn new(
        height: usize,
        rows: usize,
        width: usize,
        resident: bool,
        stream: Arc<CudaStream>,
        pool: &CudaMemPool,
    ) -> Self {
        if !resident {
            return Self::Host(HostMatrixBuilder::new(height, rows, width));
        }
        let stride = rows + usize::from(rows < height);
        Self::Resident(DeviceCompressedMatrixConcrete {
            values: DeviceAllocation::alloc_async_from_pool(width * stride, stream, pool).unwrap(),
            log_n: log2_strict_usize(height),
            num_poly: width,
            truly_height: rows,
            gpu_mem_height: stride,
            no_pad: rows == height,
        })
    }
    pub fn write_window<'v>(
        &'v mut self,
        start: usize,
        rows: usize,
        padding: bool,
        staging: &'v mut Option<DeviceCompressedMatrixConcrete<T>>,
        stream: Arc<CudaStream>,
        pool: &CudaMemPool,
    ) -> MatrixWrite<'v, T> {
        match self {
            Self::Resident(m) => MatrixWrite::new(m, start),
            Self::Host(m) => {
                let count = rows + usize::from(padding);
                *staging = Some(DeviceCompressedMatrixConcrete {
                    values: DeviceAllocation::alloc_async_from_pool(m.width * count, stream, pool)
                        .unwrap(),
                    log_n: m.height.ilog2() as usize,
                    num_poly: m.width,
                    truly_height: rows,
                    gpu_mem_height: count,
                    no_pad: !padding,
                });
                MatrixWrite::new(staging.as_mut().unwrap(), 0)
            }
        }
    }
    pub fn store(
        &mut self,
        tile: &DeviceCompressedMatrixConcrete<T>,
        start: usize,
        rows: usize,
        padding: bool,
        stream: &Arc<CudaStream>,
    ) {
        match self {
            Self::Host(m) => m.store(tile, start, rows, padding, stream),
            Self::Resident(m) => {
                let count = rows + usize::from(padding && !m.no_pad);
                if count > 0 && m.num_poly > 0 {
                    crate::cudart::error::cuda_check(unsafe {
                        crate::cudart::binding::cudaMemcpy2DAsync(
                            m.values.as_mut_ptr().add(start).cast(),
                            m.gpu_mem_height * size_of::<T>(),
                            tile.values.as_ptr().cast(),
                            tile.gpu_mem_height * size_of::<T>(),
                            count * size_of::<T>(),
                            m.num_poly,
                            crate::cudart::binding::cudaMemcpyKind_cudaMemcpyDeviceToDevice,
                            stream.as_raw(),
                        )
                    })
                    .unwrap();
                }
            }
        }
    }
    pub fn finish(self) -> MatrixStorage<T> {
        match self {
            Self::Host(m) => m.finish(),
            Self::Resident(m) => MatrixStorage::Resident(m),
        }
    }
}

impl<T: Field> From<DeviceCompressedMatrixConcrete<T>> for MatrixStorage<T> {
    fn from(matrix: DeviceCompressedMatrixConcrete<T>) -> Self {
        Self::Resident(matrix)
    }
}

unsafe extern "C" {
    fn stage_packed_rows(
        columns: *const c_void,
        width: u32,
        start: u32,
        active: u32,
        count: u32,
        output: *mut c_void,
        stream: crate::cudart::binding::cudaStream_t,
    ) -> crate::cudart::binding::cudaError_t;
    fn stage_matrix_rows(
        source: DeviceCompressedMatrixRef_,
        start: u32,
        height: u32,
        output: *mut c_void,
        element_size: u32,
        stream: crate::cudart::binding::cudaStream_t,
    ) -> crate::cudart::binding::cudaError_t;
}

/// Non-owning column-major device view with `2^log_n` elements per column.
/// Copying the descriptor does not extend allocation lifetime or order stream access.
#[derive(Clone, Copy, Debug)]
pub struct DeviceMatrixRef<T: Sized> {
    pub ptr: *mut T,
    /// Log2 logical evaluation height.
    pub log_n: usize,
    /// Number of polynomial columns.
    pub num_poly: usize,
}
impl<T: Sized> DeviceMatrixRef<T> {
    pub fn as_c_void_ptr(&self) -> *const c_void {
        self.ptr.cast()
    }
}

/// Own a column-major compressed matrix: element `(row, column)` is at
/// `row + column * gpu_mem_height`. Logical height is `2^log_n`; physical
/// column stride is `gpu_mem_height`, which may retain a single padding row
/// instead of materializing every logical repeated row. Field values use the
/// representation expected by the selected CUDA kernel.
#[derive(Default)]
pub struct DeviceCompressedMatrixConcrete<T: Copy> {
    pub values: DeviceAllocation<T>,
    /// Log2 logical evaluation height.
    pub log_n: usize,
    /// Number of polynomial columns.
    pub num_poly: usize,
    /// Number of explicit active rows, excluding the retained padding representative.
    pub truly_height: usize,
    /// Physical column stride in elements, including retained padding/capacity.
    pub gpu_mem_height: usize,
    /// Whether logical rows are fully materialized without a repeated padding row.
    pub no_pad: bool,
}

impl<T: Field> DeviceCompressedMatrixConcrete<T> {
    /// Upload compressed host rows and padding using the production column-major layout.
    pub fn from_host(
        host_matrix: &CompressedMatrix<T>,
        stream: Arc<CudaStream>,
        mem_pool: &CudaMemPool,
    ) -> Self {
        let log_n = log2_strict_usize(host_matrix.total_height);
        let num_poly = host_matrix.main.width;
        let truly_height = host_matrix.main.height();
        let no_pad = matches!(host_matrix.padding_row, PaddingRow::None);
        let gpu_mem_height =
            if no_pad { host_matrix.total_height } else { (truly_height + 1).div_ceil(32) * 32 };
        let mut host_slice = vec![T::zero(); num_poly * gpu_mem_height];
        for row in 0..truly_height {
            for poly_index in 0..num_poly {
                host_slice[row + poly_index * gpu_mem_height] =
                    host_matrix.main.get(row, poly_index);
            }
        }
        if no_pad == false {
            let padding = padding_row_to_base_vec(&host_matrix.padding_row);
            for poly_index in 0..num_poly {
                host_slice[truly_height + poly_index * gpu_mem_height] = padding[poly_index];
            }
        }
        let values = {
            let alloc = DeviceAllocation::alloc_async_from_pool(host_slice.len(), stream, mem_pool)
                .expect("from_host alloc_async_from_pool failed");
            alloc.copy_from_host_owned(host_slice).expect("from_host copy_from_host failed");
            alloc
        };
        Self { values, log_n, num_poly, truly_height, gpu_mem_height, no_pad }
    }
}

impl<T: Copy> DeviceCompressedMatrixConcrete<T> {
    pub fn row_window(
        &self,
        start: usize,
        rows: usize,
        padding: bool,
        stream: Arc<CudaStream>,
        pool: &CudaMemPool,
    ) -> Self {
        let stride = rows + usize::from(padding);
        let values = DeviceAllocation::<T>::alloc_async_from_pool(
            self.num_poly * stride,
            stream.clone(),
            pool,
        )
        .expect("device row window allocation");
        unsafe {
            crate::cudart::error::cuda_check(stage_matrix_rows(
                self.as_ref().into(),
                start as u32,
                stride as u32,
                values.as_mut_ptr().cast(),
                size_of::<T>() as u32,
                stream.as_raw(),
            ))
            .expect("CUDA matrix row staging launch");
        }
        Self {
            values,
            log_n: rows.max(2).next_power_of_two().ilog2() as usize,
            num_poly: self.num_poly,
            truly_height: rows,
            gpu_mem_height: stride,
            no_pad: !padding,
        }
    }
    pub fn as_ref(&self) -> DeviceCompressedMatrixRef<T> {
        DeviceCompressedMatrixRef {
            ptr: self.values.as_ptr() as *mut T,
            log_n: self.log_n,
            num_poly: self.num_poly,
            truly_height: self.truly_height,
            gpu_mem_height: self.gpu_mem_height,
            no_pad: self.no_pad,
        }
    }
}

/// Borrow a compressed matrix using the owner's logical/physical layout.
/// The raw pointer does not carry a Rust lifetime; its owner must cover all queued
/// kernel accesses, and callers order writes or retirement across streams.
#[derive(Clone, Copy, Debug)]
pub struct DeviceCompressedMatrixRef<T: Sized> {
    pub ptr: *mut T,
    /// Log2 logical evaluation height.
    pub log_n: usize,
    /// Number of polynomial columns.
    pub num_poly: usize,
    /// Number of explicit active rows, excluding the retained padding representative.
    pub truly_height: usize,
    /// Physical column stride in elements, including retained padding/capacity.
    pub gpu_mem_height: usize,
    /// Whether logical rows are fully materialized without a repeated padding row.
    pub no_pad: bool,
}

/// POD view with the same binary layout as CUDA matrix.cuh::DeviceCompressedMatrixRef_.
/// Dimensions/counts use u32; the pointer and no_pad flag retain their C ABI representations.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct DeviceCompressedMatrixRef_ {
    pub ptr: *mut c_void,
    pub log_n: u32,
    pub num_poly: u32,
    pub truly_height: u32,
    pub gpu_mem_height: u32,
    /// Whether logical rows are fully materialized without a repeated padding row.
    pub no_pad: bool,
}

impl<T: Sized> From<DeviceCompressedMatrixRef<T>> for DeviceCompressedMatrixRef_ {
    fn from(value: DeviceCompressedMatrixRef<T>) -> Self {
        assert!(value.log_n < 32, "matrix height exceeds the CUDA u32 ABI");
        let elements = value
            .num_poly
            .checked_mul(value.gpu_mem_height)
            .expect("matrix physical size overflow");
        if elements != 0 {
            u32::try_from(elements - 1).expect("matrix source offset exceeds the CUDA u32 ABI");
        }
        Self {
            ptr: value.ptr as _,
            log_n: u32::try_from(value.log_n).expect("matrix log_n exceeds the CUDA u32 ABI"),
            num_poly: u32::try_from(value.num_poly)
                .expect("matrix num_poly exceeds the CUDA u32 ABI"),
            truly_height: u32::try_from(value.truly_height)
                .expect("matrix truly_height exceeds the CUDA u32 ABI"),
            gpu_mem_height: u32::try_from(value.gpu_mem_height)
                .expect("matrix gpu_mem_height exceeds the CUDA u32 ABI"),
            no_pad: value.no_pad,
        }
    }
}

impl<T: Copy> From<&DeviceCompressedMatrixConcrete<T>> for DeviceCompressedMatrixRef<T> {
    fn from(value: &DeviceCompressedMatrixConcrete<T>) -> Self {
        Self {
            ptr: value.values.as_ptr() as *mut T,
            log_n: value.log_n as _,
            num_poly: value.num_poly as _,
            truly_height: value.truly_height as _,
            gpu_mem_height: value.gpu_mem_height as _,
            no_pad: value.no_pad,
        }
    }
}

impl<T: Copy> From<&DeviceCompressedMatrixConcrete<T>> for DeviceCompressedMatrixRef_ {
    fn from(value: &DeviceCompressedMatrixConcrete<T>) -> Self {
        DeviceCompressedMatrixRef::from(value).into()
    }
}

unsafe impl<T: Copy> Send for DeviceCompressedMatrixConcrete<T> where T: Send {}
unsafe impl<T: Copy> Sync for DeviceCompressedMatrixConcrete<T> where T: Sync {}

#[cfg(all(test, target_pointer_width = "64"))]
mod ffi_shape_tests {
    use super::*;

    #[test]
    fn matrix_ffi_checks_physical_offset_without_allocating() {
        let mut source = DeviceCompressedMatrixRef::<u32> {
            ptr: std::ptr::null_mut(),
            log_n: 31,
            num_poly: 2,
            truly_height: 1 << 31,
            gpu_mem_height: 1 << 31,
            no_pad: true,
        };
        // Exactly 2^32 elements still have a representable final u32 offset.
        let accepted = DeviceCompressedMatrixRef_::from(source);
        assert_eq!(accepted.gpu_mem_height, 1 << 31);
        source.gpu_mem_height += 1;
        assert!(std::panic::catch_unwind(|| DeviceCompressedMatrixRef_::from(source)).is_err());
        source.gpu_mem_height = 1;
        source.log_n = 32;
        assert!(std::panic::catch_unwind(|| DeviceCompressedMatrixRef_::from(source)).is_err());
    }
}

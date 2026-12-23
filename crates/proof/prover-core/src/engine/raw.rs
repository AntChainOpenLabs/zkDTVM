//! Original host rows. Packed witnesses retain their one narrow backing through
//! direct algebra reads and the last CUDA encoding/query reader.
use crate::engine::working_set::Lease;
use p3_field::Field;
use p3_matrix::{
    compressed::{CompressedMatrix, PaddingPosition},
    Dimensions, Matrix,
};
use std::{
    convert::Infallible,
    ops::Range,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
};

#[derive(Clone, Copy, Debug, PartialOrd, Ord, PartialEq, Eq, Hash)]
pub struct MatrixId(u64);

impl MatrixId {
    pub fn fresh() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Self(NEXT.fetch_add(1, Ordering::Relaxed))
    }
}

/// A dense original shares its identity with all owners of the same backing.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
#[serde(transparent)]
pub struct IdentifiedMatrix<F> {
    #[serde(skip, default = "MatrixId::fresh")]
    id: MatrixId,
    matrix: Arc<CompressedMatrix<F>>,
}

impl<F> IdentifiedMatrix<F> {
    pub fn new(matrix: CompressedMatrix<F>) -> Self {
        Self::from_arc(Arc::new(matrix))
    }
    pub fn from_arc(matrix: Arc<CompressedMatrix<F>>) -> Self {
        Self { id: MatrixId::fresh(), matrix }
    }
    pub fn id(&self) -> MatrixId {
        self.id
    }
    pub fn view(&self) -> DenseRows<'_, F> {
        DenseRows { matrix: &self.matrix, id: Some(self.id) }
    }
    pub fn original(&self) -> Arc<CompressedMatrix<F>> {
        Arc::clone(&self.matrix)
    }
}

impl<F> std::ops::Deref for IdentifiedMatrix<F> {
    type Target = CompressedMatrix<F>;
    fn deref(&self) -> &Self::Target {
        &self.matrix
    }
}

impl<F> AsRef<CompressedMatrix<F>> for IdentifiedMatrix<F> {
    fn as_ref(&self) -> &CompressedMatrix<F> {
        &self.matrix
    }
}

pub struct DenseRows<'a, F> {
    pub matrix: &'a CompressedMatrix<F>,
    pub id: Option<MatrixId>,
}

impl<F> Copy for DenseRows<'_, F> {}
impl<F> Clone for DenseRows<'_, F> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<'a, F> From<&'a CompressedMatrix<F>> for DenseRows<'a, F> {
    fn from(matrix: &'a CompressedMatrix<F>) -> Self {
        Self { matrix, id: None }
    }
}
impl<F> std::ops::Deref for DenseRows<'_, F> {
    type Target = CompressedMatrix<F>;
    fn deref(&self) -> &Self::Target {
        self.matrix
    }
}

/// Native KoalaBear storage shared by packed host witnesses and CUDA.
pub fn val_to_raw(value: crate::protocol::Val) -> [u8; 4] {
    // KoalaBear is transparent over its Montgomery u32 storage.
    unsafe { core::mem::transmute(value) }
}

/// Decode a word previously encoded by the packed witness producer.
pub fn val_from_raw(bytes: [u8; 4]) -> crate::protocol::Val {
    // Packed storage contains the native Montgomery representation.
    unsafe { core::mem::transmute(bytes) }
}

pub struct Packed<F> {
    pub id: MatrixId,
    pub bytes: PackedBytes,
    pub widths: Vec<u8>,
    pub offsets: Vec<usize>,
    pub stored: usize,
    pub height: usize,
    pub lease: Option<Arc<Lease>>,
    pub decode: fn([u8; 4]) -> F,
}

/// Width zero denotes one bit per row, in little-endian 32-row words.
pub fn plane_bytes(width: usize, rows: usize) -> usize {
    if width == 0 {
        rows.div_ceil(32) * 4
    } else {
        rows * width
    }
}

pub fn plane_start(width: usize, row: usize) -> usize {
    if width == 0 {
        row / 32 * 4
    } else {
        row * width
    }
}

/// Native OriginalColumn stride tag for a bit plane, plus the bit offset in its first word.
pub const BIT_PLANE_STRIDE: u32 = 0x6000_0000;

pub trait ParkedBytes: Send + Sync {
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn completed(&self) -> &[u8];
}

#[derive(Clone)]
pub enum PackedBytes {
    Owned(Arc<Vec<u8>>),
    Parked(Arc<dyn ParkedBytes>),
}

impl PackedBytes {
    pub fn len(&self) -> usize {
        match self {
            Self::Owned(bytes) => bytes.len(),
            Self::Parked(bytes) => bytes.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn as_slice(&self) -> &[u8] {
        match self {
            Self::Owned(bytes) => bytes,
            Self::Parked(bytes) => bytes.completed(),
        }
    }
}

impl std::ops::Deref for PackedBytes {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

/// The resident row handle owns the backend allocation. Four-byte planes use the native
/// Montgomery representation; shorter planes contain unsigned integers.
pub struct Resident<F, R> {
    pub id: MatrixId,
    pub backing: R,
    pub widths: Vec<u8>,
    pub stored: usize,
    pub height: usize,
    pub padding: Vec<F>,
}

impl<F: Field> Packed<F> {
    pub fn get(&self, row: usize, col: usize) -> F {
        let width = usize::from(self.widths[col]);
        let row = row.min(self.stored);
        let offset = self.offsets[col] + plane_start(width, row);
        match width {
            0 => F::from_bool((self.bytes[offset + (row % 32) / 8] >> (row % 8)) & 1 != 0),
            1 => F::from_canonical_u8(self.bytes[offset]),
            2 => F::from_canonical_u16(u16::from_ne_bytes(
                self.bytes[offset..offset + 2].try_into().unwrap(),
            )),
            4 => (self.decode)(self.bytes[offset..offset + 4].try_into().unwrap()),
            _ => unreachable!("packed original column width"),
        }
    }
}

/// Original rows at the backend boundary carry the backend's allocation type.
pub enum BackendTrace<R> {
    Compressed(IdentifiedMatrix<crate::protocol::Val>),
    Packed(Arc<Packed<crate::protocol::Val>>),
    Resident(Arc<Resident<crate::protocol::Val, R>>),
}

impl<R> Clone for BackendTrace<R> {
    fn clone(&self) -> Self {
        match self {
            Self::Compressed(matrix) => Self::Compressed(matrix.clone()),
            Self::Packed(matrix) => Self::Packed(Arc::clone(matrix)),
            Self::Resident(matrix) => Self::Resident(Arc::clone(matrix)),
        }
    }
}

/// Host-owned original rows produced before the numerical backend is selected.
#[derive(Clone)]
pub enum HostTrace {
    Compressed(IdentifiedMatrix<crate::protocol::Val>),
    Packed(Arc<Packed<crate::protocol::Val>>),
}

impl HostTrace {
    pub fn admitted_raw_bytes(&self) -> usize {
        match self {
            Self::Compressed(m) => {
                (m.main.values.capacity() + m.cached_padding_row.capacity())
                    * size_of::<crate::protocol::Val>()
            }
            Self::Packed(_) => 0,
        }
    }
}

impl From<CompressedMatrix<crate::protocol::Val>> for HostTrace {
    fn from(value: CompressedMatrix<crate::protocol::Val>) -> Self {
        Self::Compressed(IdentifiedMatrix::new(value))
    }
}

impl<R> From<HostTrace> for BackendTrace<R> {
    fn from(value: HostTrace) -> Self {
        match value {
            HostTrace::Compressed(matrix) => Self::Compressed(matrix),
            HostTrace::Packed(matrix) => Self::Packed(matrix),
        }
    }
}

impl<R> BackendTrace<R> {
    pub fn admitted_raw_bytes(&self) -> usize {
        match self {
            Self::Compressed(m) => {
                (m.main.values.capacity() + m.cached_padding_row.capacity())
                    * size_of::<crate::protocol::Val>()
            }
            Self::Packed(_) | Self::Resident(_) => 0,
        }
    }
}

impl<R> From<Arc<CompressedMatrix<crate::protocol::Val>>> for BackendTrace<R> {
    fn from(value: Arc<CompressedMatrix<crate::protocol::Val>>) -> Self {
        Self::Compressed(IdentifiedMatrix::from_arc(value))
    }
}
impl<R> From<CompressedMatrix<crate::protocol::Val>> for BackendTrace<R> {
    fn from(value: CompressedMatrix<crate::protocol::Val>) -> Self {
        Self::Compressed(IdentifiedMatrix::new(value))
    }
}

impl<R> From<IdentifiedMatrix<crate::protocol::Val>> for BackendTrace<R> {
    fn from(value: IdentifiedMatrix<crate::protocol::Val>) -> Self {
        Self::Compressed(value)
    }
}

pub enum Rows<'a, F, R = Infallible> {
    Compressed(DenseRows<'a, F>),
    Packed(&'a Packed<F>),
    Resident(&'a Resident<F, R>),
}

impl<F, R> Copy for Rows<'_, F, R> {}
impl<F, R> Clone for Rows<'_, F, R> {
    fn clone(&self) -> Self {
        *self
    }
}

pub trait RowBacking<F: Field, R = Infallible> {
    fn rows(&self) -> Rows<'_, F, R>;
}
impl RowBacking<crate::protocol::Val> for HostTrace {
    fn rows(&self) -> Rows<'_, crate::protocol::Val> {
        match self {
            Self::Compressed(matrix) => Rows::Compressed(matrix.view()),
            Self::Packed(matrix) => Rows::Packed(matrix),
        }
    }
}
impl<F: Field, R> RowBacking<F, R> for Arc<CompressedMatrix<F>> {
    fn rows(&self) -> Rows<'_, F, R> {
        Rows::Compressed(self.as_ref().into())
    }
}
impl<R> RowBacking<crate::protocol::Val, R> for BackendTrace<R> {
    fn rows(&self) -> Rows<'_, crate::protocol::Val, R> {
        match self {
            Self::Compressed(m) => Rows::Compressed(m.view()),
            Self::Packed(m) => Rows::Packed(m),
            Self::Resident(m) => Rows::Resident(m),
        }
    }
}

impl<F: Field, R> Rows<'_, F, R> {
    pub fn dimensions(self) -> Dimensions {
        match self {
            Self::Compressed(m) => m.dimensions(),
            Self::Packed(m) => Dimensions { width: m.widths.len(), height: m.height },
            Self::Resident(m) => Dimensions { width: m.widths.len(), height: m.height },
        }
    }
    pub fn height(self) -> usize {
        self.dimensions().height
    }
    pub fn get(self, row: usize, col: usize) -> F {
        match self {
            Self::Compressed(m) => m.get(row, col),
            Self::Packed(m) => m.get(row, col),
            Self::Resident(m) if row >= m.stored => m.padding[col],
            Self::Resident(_) => unreachable!("resident values require the numerical backend"),
        }
    }
    pub fn extent(self) -> Range<usize> {
        match self {
            Self::Compressed(m) => row_extent(m.matrix),
            Self::Packed(m) => 0..m.stored,
            Self::Resident(m) => 0..m.stored,
        }
    }
}

pub(crate) fn row_extent<F: Field>(matrix: &CompressedMatrix<F>) -> Range<usize> {
    let n = matrix.stored_height();
    if matrix.padding_position == PaddingPosition::Front {
        matrix.total_height - n..matrix.total_height
    } else {
        0..n
    }
}

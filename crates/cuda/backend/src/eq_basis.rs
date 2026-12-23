//! Shared equality tables and tile weights for CUDA row operations.

use crate::{pcs_config::BackendChallenge as E, row_eval::numerics::Terminal};
use cuda_kernels::{
    cudart::{allocation::DeviceAllocation, error::cuda_check},
    sumcheck::build_eq_polynomial_pyramid_cuda,
};
use p3_field::AbstractField;

/// Layer `bit` has `2^bit` equality coefficients starting at offset `2^bit-1`.
pub(crate) struct EqPyramid {
    point: Vec<E>,
    data: DeviceAllocation<E>,
    upper: Option<DeviceAllocation<E>>,
    prepend: bool,
}

impl EqPyramid {
    pub(crate) fn new(d: &Terminal<'_>, point: &[E]) -> Result<Self, &'static str> {
        Self::for_rows(d, point, None)
    }

    pub(crate) fn for_rows(
        d: &Terminal<'_>,
        point: &[E],
        split_bit: Option<usize>,
    ) -> Result<Self, &'static str> {
        const MIN_SPLIT_BIT: usize = 10;

        let h = point.len();
        if h == 0 {
            return Ok(Self { point: Vec::new(), data: d.alloc(0)?, upper: None, prepend: false });
        }
        let total = (1usize << h) - 1;
        if let Some(bit) = split_bit.filter(|&bit| bit < h && bit >= MIN_SPLIT_BIT) {
            let lower = (1usize << bit) - 1;
            let data = d.alloc::<E>(lower)?;
            let upper = d.alloc::<E>(total - lower)?;
            let challenges = d.upload(&point[..h - 1])?;
            // Both outputs remain exclusively owned and stream ordered.
            cuda_check(unsafe {
                cuda_kernels::sumcheck::build_eq_split_cuda(
                    (h - 1) as u32,
                    challenges.as_ptr().cast(),
                    data.as_mut_ptr().cast(),
                    bit as u32,
                    upper.as_mut_ptr().cast(),
                    d.stream.as_raw(),
                )
            })
            .map_err(|_| "CUDA split equality layers")?;
            return Ok(Self { point: point.to_vec(), data, upper: Some(upper), prepend: false });
        }
        let data = Self::layers(d, &point[..h - 1], false)?;
        Ok(Self { point: point.to_vec(), data, upper: None, prepend: false })
    }

    /// Full pyramid including layer `point.len()` (used by `joint_many` lookup_point `short` eval).
    pub(crate) fn new_inclusive(d: &Terminal<'_>, point: &[E]) -> Result<Self, &'static str> {
        Self::inclusive(d, point, false)
    }

    /// Equality layers on the remaining low bits after binding the high bits.
    pub(crate) fn new_suffix(d: &Terminal<'_>, point: &[E]) -> Result<Self, &'static str> {
        Self::inclusive(d, point, true)
    }

    fn inclusive(d: &Terminal<'_>, point: &[E], prepend: bool) -> Result<Self, &'static str> {
        let data = Self::layers(d, point, prepend)?;
        Ok(Self { point: point.to_vec(), data, upper: None, prepend })
    }

    fn layers(
        d: &Terminal<'_>,
        point: &[E],
        prepend: bool,
    ) -> Result<DeviceAllocation<E>, &'static str> {
        if point.is_empty() {
            return d.upload(&[E::one()]);
        }
        let challenges = d.upload(point)?;
        let data = d.alloc::<E>((2usize << point.len()) - 1)?;
        cuda_check(unsafe {
            build_eq_polynomial_pyramid_cuda(
                point.len() as u32,
                challenges.as_ptr().cast(),
                data.as_mut_ptr().cast(),
                prepend,
                d.stream.as_raw(),
            )
        })
        .map_err(|_| "CUDA build eq polynomial pyramid launch")?;
        Ok(data)
    }

    /// After the second round only layers below the just-consumed bit remain.
    /// Keep the full challenge point for indexing and host-side range masses.
    pub(crate) fn retain_lower_layers(&mut self, bit: usize) {
        let len = (1usize << bit) - 1;
        // A shorter point may fit entirely in the lower allocation.
        assert!(self.data.len() <= len);
        if self.upper.is_some() {
            assert_eq!(self.data.len(), len);
            self.upper = None;
        }
    }

    pub(crate) fn layer_ptr(&self, bit: usize) -> *const std::ffi::c_void {
        let size = 1usize << bit;
        let offset = size - 1;
        let (data, start) = if offset < self.data.len() {
            (&self.data, offset)
        } else {
            (self.upper.as_ref().expect("active equality layer"), offset - self.data.len())
        };
        assert!(start + size <= data.len());
        unsafe { data.as_ptr().add(start).cast() }
    }

    pub(crate) fn point(&self) -> &[E] {
        &self.point
    }

    /// Exact sum over the first `count` entries of this layer.
    pub(crate) fn prefix_mass(&self, bit: usize, count: usize) -> E {
        let first = if self.prepend { self.point.len() - bit } else { 0 };
        prefix_mass(&self.point[first..first + bit], count)
    }

    pub(crate) fn range_mass(&self, bit: usize, start: usize, end: usize) -> E {
        if start >= end {
            return E::zero();
        }
        self.prefix_mass(bit, end) - self.prefix_mass(bit, start)
    }
}

pub(crate) fn tile_eq(point: &[E], start: usize, rows: usize) -> (E, &[E]) {
    let bits = rows.ilog2() as usize;
    let (prefix, suffix) = point.split_at(point.len() - bits);
    let anchor = start / rows;
    (prefix_weight(prefix, anchor), suffix)
}

pub(crate) fn prefix_weight(point: &[E], index: usize) -> E {
    point
        .iter()
        .enumerate()
        .map(|(i, &z)| if index >> (point.len() - 1 - i) & 1 != 0 { z } else { E::one() - z })
        .product()
}

/// Mass of Boolean addresses less than bound, without expanding a repeated run.
pub(crate) fn prefix_mass(point: &[E], bound: usize) -> E {
    if bound == 0 {
        return E::zero();
    }
    if bound >= 1 << point.len() {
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

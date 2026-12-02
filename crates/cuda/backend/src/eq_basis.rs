//! Shared equality tables and tile weights for CUDA row operations.

use crate::{pcs_config::BackendChallenge as E, row_eval::numerics::Terminal};
use cuda_kernels::{
    cudart::{
        allocation::DeviceAllocation,
        binding::{cudaMemcpyAsync, cudaMemcpyKind_cudaMemcpyDeviceToDevice},
        error::cuda_check,
    },
    sumcheck::build_eq_polynomial_pyramid_cuda,
};
use p3_field::AbstractField;

/// Layer `bit` has `2^bit` equality coefficients starting at offset `2^bit-1`.
pub(crate) struct EqPyramid {
    point: Vec<E>,
    data: DeviceAllocation<E>,
    prepend: bool,
}

impl EqPyramid {
    pub(crate) fn new(d: &Terminal<'_>, point: &[E]) -> Result<Self, &'static str> {
        let h = point.len();
        if h == 0 {
            return Ok(Self { point: Vec::new(), data: d.alloc(0)?, prepend: false });
        }
        let total = (1usize << h) - 1;
        let data = d.alloc::<E>(total)?;
        if h == 1 {
            let one = d.upload(vec![E::one()])?;
            cuda_check(unsafe {
                cudaMemcpyAsync(
                    data.as_mut_ptr().cast(),
                    one.as_ptr().cast(),
                    size_of::<E>(),
                    cudaMemcpyKind_cudaMemcpyDeviceToDevice,
                    d.stream.as_raw(),
                )
            })
            .map_err(|_| "CUDA eq pyramid root copy")?;
        } else {
            let challenges = d.upload(point[..h - 1].to_vec())?;
            unsafe {
                cuda_kernels::cudart::error::cuda_check(build_eq_polynomial_pyramid_cuda(
                    (h - 1) as u32,
                    challenges.as_ptr().cast(),
                    data.as_mut_ptr().cast(),
                    false,
                    d.stream.as_raw(),
                ))
                .map_err(|_| "CUDA build eq polynomial pyramid launch")?;
            }
        }
        Ok(Self { point: point.to_vec(), data, prepend: false })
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
        let h = point.len();
        let total = (2usize << h) - 1;
        let data = d.alloc::<E>(total)?;
        if h == 0 {
            let one = d.upload(vec![E::one()])?;
            cuda_check(unsafe {
                cudaMemcpyAsync(
                    data.as_mut_ptr().cast(),
                    one.as_ptr().cast(),
                    size_of::<E>(),
                    cudaMemcpyKind_cudaMemcpyDeviceToDevice,
                    d.stream.as_raw(),
                )
            })
            .map_err(|_| "CUDA eq pyramid root copy")?;
        } else {
            let challenges = d.upload(point.to_vec())?;
            unsafe {
                cuda_kernels::cudart::error::cuda_check(build_eq_polynomial_pyramid_cuda(
                    h as u32,
                    challenges.as_ptr().cast(),
                    data.as_mut_ptr().cast(),
                    prepend,
                    d.stream.as_raw(),
                ))
                .map_err(|_| "CUDA build eq polynomial pyramid launch")?;
            }
        }
        Ok(Self { point: point.to_vec(), data, prepend })
    }

    pub(crate) fn layer_ptr(&self, bit: usize) -> *const std::ffi::c_void {
        unsafe { self.data.as_ptr().add((1usize << bit) - 1).cast() }
    }

    pub(crate) fn point(&self) -> &[E] {
        &self.point
    }

    /// Exact sum over the first `count` entries of this layer.
    pub(crate) fn prefix_mass(&self, bit: usize, count: usize) -> E {
        let total = 1usize << bit;
        if count == 0 {
            return E::zero();
        }
        if count >= total {
            return E::one();
        }
        let mut prefix = E::one();
        let mut sum = E::zero();
        let first = if self.prepend { self.point.len() - bit } else { 0 };
        for k in 0..bit {
            let r = self.point[first + k];
            let one_minus_r = E::one() - r;
            if (count >> (bit - 1 - k)) & 1 == 1 {
                sum += prefix * one_minus_r;
                prefix *= r;
            } else {
                prefix *= one_minus_r;
            }
        }
        sum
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
    let scale = prefix
        .iter()
        .enumerate()
        .map(|(i, &r)| if anchor >> (prefix.len() - 1 - i) & 1 == 1 { r } else { E::one() - r })
        .product();
    (scale, suffix)
}

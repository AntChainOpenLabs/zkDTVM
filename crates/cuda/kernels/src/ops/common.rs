//! Ext5 elementwise polynomial operations and reductions.
//!
//! Implemented in the CUDA equality and multilinear kernels.
//! Opaque pointers preserve the fixed base-field and five-limb extension representations required
//! by each kernel.
use std::ffi::c_void;

use crate::cudart::{
    allocation::DeviceAllocation,
    binding::{cudaError, cudaStream_t},
    error::{cuda_check, CudaResult},
    memory_pool::CudaMemPool,
    stream::CudaStream,
};
use std::sync::Arc;

type EqField = p3_field::extension::QuinticTrinomialExtensionField<prover_core::KoalaBear>;

/// Stream-owned low/high Boolean EQ tables. Transient consumers read these
/// directly; persistent consumers materialize their dense output once.
pub struct EqFactors {
    storage: DeviceAllocation<EqField>,
    pub low_bits: u32,
}
impl EqFactors {
    /// # Safety
    /// `point` covers `bias + log_n` native Ext5 values on this stream's device.
    /// It remains live until the queued construction completes; log_n fits u32 indexing.
    pub unsafe fn new(
        log_n: u32,
        bias: u32,
        point: *const c_void,
        stream: &Arc<CudaStream>,
        pool: &CudaMemPool,
    ) -> CudaResult<Self> {
        let low_bits = log_n / 2;
        let storage = DeviceAllocation::<EqField>::alloc_async_from_pool(
            (1usize << low_bits) + (1usize << (log_n - low_bits)),
            stream.clone(),
            pool,
        )?;
        cuda_check(eq_factors_cuda(
            log_n,
            low_bits,
            bias,
            point,
            storage.as_mut_ptr().cast(),
            stream.as_raw(),
        ))?;
        Ok(Self { storage, low_bits })
    }

    pub fn as_ptr(&self) -> *const c_void {
        self.storage.as_ptr().cast()
    }
}

/// Construct dense EQ using the same factor owner as one-shot consumers.
/// # Safety
/// Point covers bias+log_n native Ext5 values and output covers height <= 2^log_n
/// disjoint values, all live on the stream device through their queued readers.
pub unsafe fn get_evals_serial_ext_cuda(
    height: u32,
    log_n: u32,
    bias: u32,
    point: *const c_void,
    output: *mut c_void,
    stream: &Arc<CudaStream>,
    pool: &CudaMemPool,
) -> CudaResult<()> {
    if log_n <= 8 {
        cuda_check(eq_small_cuda(height, log_n, bias, point, output, stream.as_raw()))
    } else {
        let factors = EqFactors::new(log_n, bias, point, stream, pool)?;
        cuda_check(eq_materialize_cuda(
            height,
            factors.low_bits,
            factors.as_ptr(),
            output,
            stream.as_raw(),
        ))
    }
}

// Evaluate the equality multilinear polynomial over all Boolean points.
extern "C" {
    /// Evaluate equality coefficients for a challenge suffix.
    ///
    /// # Safety
    /// The device opening point covers `opening_point_bias + log_n` QuinticExt values;
    /// output has `height` extension elements with height at most `2^log_n`.
    /// The output must not overlap its input, and all offsets must fit native indexing.
    /// All device storage must be aligned, on the stream device, and remain live through
    /// stream completion. Outputs require exclusive writable capacity; launches do not synchronize.
    fn eq_small_cuda(
        height: u32,
        log_n: u32,
        bias: u32,
        point: *const c_void,
        output: *mut c_void,
        stream: cudaStream_t,
    ) -> crate::cudart::binding::cudaError_t;
    fn eq_factors_cuda(
        log_n: u32,
        low_bits: u32,
        bias: u32,
        point: *const c_void,
        factors: *mut c_void,
        stream: cudaStream_t,
    ) -> crate::cudart::binding::cudaError_t;
    fn eq_materialize_cuda(
        height: u32,
        low_bits: u32,
        factors: *const c_void,
        output: *mut c_void,
        stream: cudaStream_t,
    ) -> crate::cudart::binding::cudaError_t;
    /// # Safety
    /// Factors use EqFactors' layout; values has height elements and partials
    /// has ceil(height/256). Device storage remains live through completion.
    pub fn eq_weighted_partials_cuda(
        height: u32,
        low_bits: u32,
        factors: *const c_void,
        values: *const c_void,
        partials: *mut c_void,
        stream: cudaStream_t,
    ) -> crate::cudart::binding::cudaError_t;

    /// # Safety
    /// Factors contain `count` sets of low and scaled high tables of `stride`
    /// elements each. The disjoint target has `height` initialized Ext5 values.
    pub fn eq_accumulate_batch_cuda(
        height: u32,
        low_bits: u32,
        stride: u32,
        count: u32,
        factors: *const c_void,
        target: *mut c_void,
        stream: cudaStream_t,
    ) -> crate::cudart::binding::cudaError_t;
}

// Bind the least-significant variable using adjacent Boolean rows.
extern "C" {
    /// Fold adjacent extension evaluations at one host challenge.
    ///
    /// # Safety
    /// `r` is one host QuinticExt value read before return, input has `2*mle_half` values, and
    /// output has `mle_half` values. Use disjoint input/output allocations; shifts/products fit
    /// u32. All device storage must be aligned, on the stream device, and remain live through
    /// stream completion. Outputs require exclusive writable capacity; launches do not synchronize.
    pub fn bound_poly_var_bottom_cuda(
        mle_half: u32,
        r: *const c_void,
        input: *const c_void,
        output: *mut c_void,
        cuda_stream: cudaStream_t,
    ) -> cudaError;
}

// Fold adjacent rows in each column of the F/Q reduction matrices.
// The current fold height is the column stride.
extern "C" {
    /// Fold adjacent row pairs of an extension column-major matrix.
    ///
    /// # Safety
    /// Input has `2*mle_half*width` QuinticExt values, output has `mle_half*width`, and
    /// `r` points to one host challenge read before return. Input/output are disjoint; products fit
    /// u32. All device storage must be aligned, on the stream device, and remain live through
    /// stream completion. Outputs require exclusive writable capacity; launches do not synchronize.
    pub fn bound_matrix_var_bottom_cuda(
        mle_half: u32,
        width: u32,
        r: *const c_void,
        input: *const c_void,
        output: *mut c_void,
        cuda_stream: cudaStream_t,
    ) -> crate::cudart::binding::cudaError_t;

    /// Fold two extension columns at the same challenge.
    ///
    /// # Safety
    /// The stream owns both disjoint inputs (2 * half elements each) and
    /// outputs (half elements each). The host challenge is copied at launch.
    pub fn bound_scalar_pair_cuda(
        half: u32,
        r: *const c_void,
        f: *const c_void,
        eq: *const c_void,
        out_f: *mut c_void,
        out_eq: *mut c_void,
        stream: cudaStream_t,
    ) -> crate::cudart::binding::cudaError_t;
}

// Retained pair-product round partials.
// Physical round-zero batches read committed base SOA; factored batches and
// later rounds read Ext column-major. Q is Ext column-major.
// Each block emits one adjacent (g0, g2) pair for cuda_pair_sum_ext.
extern "C" {
    /// Reduce adjacent scalar F/EQ pairs to the two sumcheck evaluations.
    /// # Safety
    /// F and EQ hold 2*half Ext5 values. The disjoint, stream-owned scratch
    /// contains 2*blocks Ext5 partials, two Ext5 results and one zeroed
    /// u32 arrival counter. All owners stay live through stream completion.
    pub fn scalar_pair_round_cuda(
        half: u32,
        blocks: u32,
        f: *const c_void,
        eq: *const c_void,
        partials: *mut c_void,
        sums: *mut c_void,
        arrivals: *mut u32,
        cuda_stream: cudaStream_t,
    ) -> crate::cudart::binding::cudaError_t;

    /// Emit compact adjacent `(g0, g2)` partials. The existing generic
    /// `cuda_pair_sum_ext` owner performs the device reduction.
    /// # Safety
    /// `f` and `q` read extension matrices with column stride `2*mle_half`.
    /// `partials` must hold the adjacent `(g0,g2)` pair emitted by every launched block,
    /// using the launch geometry in cuda/open/mult_poly.cu; it must not overlap inputs.
    /// All device storage must be aligned, on the stream device, and remain live through
    /// stream completion. Outputs require exclusive writable capacity; launches do not synchronize.
    pub fn pair_product_round_fused_cuda(
        mle_half: u32,
        width: u32,
        f: *const c_void,
        q: *const c_void,
        partials: *mut c_void,
        cuda_stream: cudaStream_t,
    ) -> crate::cudart::binding::cudaError_t;

    /// Round-zero variant that consumes committed base SOA directly.
    /// # Safety
    /// `f_base_soa` is committed base storage with column stride `stack_height`;
    /// `q` contains `2*mle_half*width` column-major QuinticExt values. Partials need two extension elements
    /// per launched block and must not overlap inputs; all mapped offsets fit the allocation.
    /// All device storage must be aligned, on the stream device, and remain live through
    /// stream completion. Outputs require exclusive writable capacity; launches do not synchronize.
    pub fn pair_product_base_round_fused_cuda(
        mle_half: u32,
        width: u32,
        stack_height: u32,
        f_base_soa: *const c_void,
        q: *const c_void,
        partials: *mut c_void,
        cuda_stream: cudaStream_t,
    ) -> crate::cudart::binding::cudaError_t;
}

// First fold: base F and extension Q become half-height extension matrices in column order.
extern "C" {
    /// Fold committed base SOA and extension Q into separate extension matrices.
    ///
    /// # Safety
    /// Base storage describes `width` valid columns of stride `stack_height`;
    /// Q has `2*mle_half*width` extension elements; each output needs `mle_half*width`.
    /// `r` is one host extension challenge read before return; outputs do not overlap input or each
    /// other. All device storage must be aligned, on the stream device, and remain live through
    /// stream completion. Outputs require exclusive writable capacity; launches do not synchronize.
    pub fn bound_base_f_and_ext_q_matrix_var_bottom_cuda(
        mle_half: u32,
        width: u32,
        stack_height: u32,
        r: *const c_void,
        f_base_soa: *const c_void,
        q: *const c_void,
        f_output: *mut c_void,
        q_output: *mut c_void,
        cuda_stream: cudaStream_t,
    ) -> crate::cudart::binding::cudaError_t;
}

// ===== stacked base SOA × Q(u) -> combined Ext =====
// Each thread lifts one base SoA row directly, without an F round trip, reordering or temporary Ext
// matrix. combined[row] += sum_col(from_base(base_soa[row + col * stack_height]) * q[col]).
extern "C" {
    /// Accumulate a weighted sum of committed base columns into an extension vector.
    ///
    /// # Safety
    /// `q` has `width` device extension coefficients and `combined` has `stack_height`
    /// initialized extension elements. The accumulation output must not overlap its inputs.
    /// All device storage must be aligned, on the stream device, and remain live through
    /// stream completion. Outputs require exclusive writable capacity; launches do not synchronize.
    pub fn stacked_base_soa_q_row_accumulate_cuda(
        base_soa: *const c_void,
        q: *const c_void,
        combined: *mut c_void,
        stack_height: u32,
        width: u32,
        cuda_stream: cudaStream_t,
    ) -> crate::cudart::binding::cudaError_t;
}

#[cfg(test)]
mod eq_tests {
    use super::*;
    use p3_field::{AbstractExtensionField, AbstractField};

    #[test]
    fn factored_eq_dense_and_direct_consumers_match_independent_cpu() {
        let stream = Arc::new(CudaStream::new().unwrap());
        let pool = CudaMemPool::create_perf().unwrap();
        let value = |i: usize| {
            EqField::from_base_slice(&core::array::from_fn::<_, 5, _>(|j| {
                prover_core::KoalaBear::from_canonical_u32((i * 37 + j * 127 + 1) as u32)
            }))
        };
        for d in [0u32, 3, 11] {
            let n = 1usize << d;
            let mut point = (0..d as usize + 2).map(value).collect::<Vec<_>>();
            if d > 1 {
                point[2] = EqField::zero();
                point[3] = EqField::one();
            }
            // Direct scalar row weights, independent of the factor split/construction.
            let eq = (0..n)
                .map(|row| {
                    (0..d)
                        .map(|j| {
                            let z = point[2 + j as usize];
                            if (row >> (d - 1 - j)) & 1 == 1 {
                                z
                            } else {
                                EqField::one() - z
                            }
                        })
                        .product::<EqField>()
                })
                .collect::<Vec<_>>();
            let values = (0..n).map(|i| value(i + 100)).collect::<Vec<_>>();
            let expected = values.iter().zip(&eq).map(|(&f, &q)| f * q).sum::<EqField>();
            let p = DeviceAllocation::from_host_slice(&point, None, None).unwrap();
            let f = DeviceAllocation::from_host_slice(&values, None, None).unwrap();
            let dense = DeviceAllocation::<EqField>::alloc(n).unwrap();
            let partials = DeviceAllocation::<EqField>::alloc(n.div_ceil(256)).unwrap();
            let out = DeviceAllocation::<EqField>::alloc(1).unwrap();
            unsafe {
                get_evals_serial_ext_cuda(
                    n as u32,
                    d,
                    2,
                    p.as_ptr().cast(),
                    dense.as_mut_ptr().cast(),
                    &stream,
                    &pool,
                )
                .unwrap();
                let factors = EqFactors::new(d, 2, p.as_ptr().cast(), &stream, &pool).unwrap();
                crate::cudart::error::cuda_check(eq_weighted_partials_cuda(
                    n as u32,
                    factors.low_bits,
                    factors.as_ptr(),
                    f.as_ptr().cast(),
                    partials.as_mut_ptr().cast(),
                    stream.as_raw(),
                ))
                .unwrap();
                crate::cudart::error::cuda_check(crate::cuda_sum::reduce_uniform_lanes(
                    partials.as_ptr().cast(),
                    n.div_ceil(256) as u32,
                    1,
                    1,
                    std::ptr::null_mut(),
                    out.as_mut_ptr().cast(),
                    stream.as_raw(),
                ))
                .unwrap();
            }
            stream.synchronize().unwrap();
            assert_eq!(dense.to_host_vec().unwrap(), eq, "dense d={d}");
            assert_eq!(out.to_host_vec().unwrap()[0], expected, "inner product d={d}");
        }
    }
}

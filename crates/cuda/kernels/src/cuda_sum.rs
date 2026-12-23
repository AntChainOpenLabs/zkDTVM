use std::ffi::c_void;

use crate::cudart::binding::{cudaError, cudaStream_t};

extern "C" {
    /// Query scratch bytes for adjacent extension pairs.
    ///
    /// # Safety
    /// len is an even extension-element count, not a pair count. A valid CUDA device is current.
    #[link_name = "get_pair_sum_temp_storage_bytes"]
    fn pair_sum_scratch(len: usize, bytes: &mut usize) -> cudaError;
    /// Reduce adjacent point-2/point-3 pairs independently.
    ///
    /// # Safety
    /// truly_height is even and counts extension elements. Input has that many elements,
    /// output has two, and disjoint scratch covers the queried pair-reduction byte capacity.
    /// Device buffers use the stream device and native KoalaBear/QuinticExt layouts.
    /// Keep inputs unchanged and outputs exclusively writable until stream completion; the launch
    /// is queued.
    pub fn cuda_pair_sum_ext(
        input: *const c_void,
        truly_height: u32,
        output: *mut c_void,
        d_temp_storage: *mut c_void,
        temp_storage_bytes: usize,
        stream: cudaStream_t,
    ) -> cudaError;
}

/// One contiguous extension-field input segment and its output slot.
#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct RoundSegment<T> {
    pub input: *const T,
    pub length: u32,
    pub output: u32,
    pub block_end: u32,
}
// Descriptors contain device addresses only. Their enclosing round owns every
// source and output until all device submitters and native readers have joined.
unsafe impl<T: Sync> Send for RoundSegment<T> {}
unsafe impl<T: Sync> Sync for RoundSegment<T> {}
unsafe extern "C" {
    /// Sum adjacent equal-length, unit-stride extension lanes.
    ///
    /// # Safety
    /// For executable launch geometry, input holds `length * lanes` values and
    /// output holds `lanes` values. Geometry rejected before kernel execution
    /// accesses no device buffers.
    /// `blocks` is positive and `lanes * blocks` fits the launch grid. With one
    /// block, partials is unused and may be null; otherwise it holds that many
    /// partials. All three ranges are disjoint, on the stream's device, and
    /// remain live through their queued readers. Output may be a caller's slice.
    /// An empty lane sums to zero; a single block strides over the full lane.
    /// Returns the first launch error without submitting its dependent finalizer.
    pub fn reduce_uniform_lanes(
        input: *const c_void,
        length: u32,
        lanes: u32,
        blocks: u32,
        partials: *mut c_void,
        output: *mut c_void,
        stream: cudaStream_t,
    ) -> cudaError;
    /// Reduce multiple small unit-stride lanes directly to their indexed outputs.
    /// The positive-length jobs, sources and disjoint outputs live through the launch.
    pub fn reduce_small_round_segments(
        jobs: *const c_void,
        count: u32,
        output: *mut c_void,
        stream: cudaStream_t,
    ) -> cudaError;
    /// # Safety
    /// Segments and their immutable sources survive both launches on stream.
    /// block_end is a strictly increasing prefix of positive CTA counts;
    /// partials has the final count and output has every segment's native ID.
    pub fn reduce_round_segments(
        segments: *const c_void,
        count: u32,
        blocks: u32,
        partials: *mut c_void,
        output: *mut c_void,
        stream: cudaStream_t,
    ) -> cudaError;

}

#[cfg(test)]
mod tests {
    use super::reduce_uniform_lanes;
    use crate::cudart::{allocation::DeviceAllocation, stream::CudaStream};
    use p3_field::{
        extension::QuinticTrinomialExtensionField, AbstractExtensionField, AbstractField,
    };
    use prover_core::KoalaBear as F;

    type E = QuinticTrinomialExtensionField<F>;

    #[test]
    fn uniform_lanes_match_cpu_ext5_and_preserve_output_neighbors() {
        let stream = CudaStream::new().unwrap();
        for (length, lanes, blocks) in [
            (0usize, 1usize, 1u32),
            (1, 1, 1),
            (1, 5, 1),
            (255, 3, 1),
            (256, 3, 1),
            (257, 4, 1),
            (257, 4, 2),
            (1025, 4, 1),
            (1025, 4, 5),
            (4099, 3, 3),
            (0, 0, 1),
        ] {
            let value = |i: usize| {
                E::from_base_slice(&core::array::from_fn::<_, 5, _>(|c| {
                    let x = F::from_canonical_u32((i * 127 + c * 8191 + 1) as u32);
                    if (i + c) % 2 == 0 {
                        x
                    } else {
                        -x
                    }
                }))
            };
            let input = (0..(length * lanes).max(1)).map(value).collect::<Vec<_>>();
            let offset = 3;
            let initial = (0..offset + lanes + 4).map(|i| value(i + 100000)).collect::<Vec<_>>();
            // Independent scalar CPU arithmetic, with no candidate partition helper.
            let mut expected = initial.clone();
            for lane in 0..lanes {
                expected[offset + lane] = (0..length).map(|i| input[lane * length + i]).sum();
            }
            let input = DeviceAllocation::from_host_slice(&input, None, None).unwrap();
            let output = DeviceAllocation::from_host_vec(initial, None, None).unwrap();
            let partials = (blocks > 1)
                .then(|| DeviceAllocation::<E>::alloc(lanes * blocks as usize).unwrap());
            unsafe {
                crate::cudart::error::cuda_check(reduce_uniform_lanes(
                    input.as_ptr().cast(),
                    length as u32,
                    lanes as u32,
                    blocks,
                    partials.as_ref().map_or(std::ptr::null_mut(), |p| p.as_mut_ptr().cast()),
                    output.as_mut_ptr().add(offset).cast(),
                    stream.as_raw(),
                ))
                .unwrap();
            }
            stream.synchronize().unwrap();
            assert_eq!(
                output.to_host_vec().unwrap(),
                expected,
                "length={length} lanes={lanes} blocks={blocks}"
            );
        }
    }

    #[test]
    fn uniform_launch_error_returns_and_context_survives() {
        use crate::cudart::{binding::cudaError_cudaErrorInvalidConfiguration, error::cuda_check};
        let stream = CudaStream::new().unwrap();
        let input = DeviceAllocation::from_host_slice(&[E::one()], None, None).unwrap();
        let output = DeviceAllocation::from_host_slice(&[E::zero()], None, None).unwrap();
        // Both a zero grid and a grid wider than CUDA's x limit fail before
        // execution. The two-pass case must not launch a dependent finalizer
        // against the deliberately absent partial storage.
        for (lanes, blocks) in [(1, 0), (u32::MAX, 2)] {
            let status = unsafe {
                reduce_uniform_lanes(
                    input.as_ptr().cast(),
                    1,
                    lanes,
                    blocks,
                    std::ptr::null_mut(),
                    output.as_mut_ptr().cast(),
                    stream.as_raw(),
                )
            };
            assert_eq!(status, cudaError_cudaErrorInvalidConfiguration);
            assert!(cuda_check(status).is_err());
        }
        let status = unsafe {
            reduce_uniform_lanes(
                input.as_ptr().cast(),
                1,
                1,
                1,
                std::ptr::null_mut(),
                output.as_mut_ptr().cast(),
                stream.as_raw(),
            )
        };
        cuda_check(status).unwrap();
        stream.synchronize().unwrap();
        assert_eq!(output.to_host_vec().unwrap(), vec![E::one()]);
    }

    #[test]
    fn uniform_launch_error_retires_through_the_existing_permit() {
        crate::cudart::resource::run_poison_test(
            "cuda_sum::tests::uniform_launch_error_retires_through_the_existing_permit",
            launch_failure,
        );
    }

    fn launch_failure() {
        use crate::cudart::{
            error::cuda_check,
            resource::{CudaContext, CudaInFlightScope, RetirementOrder},
        };
        let session = CudaContext::new(0).unwrap().session().unwrap();
        let mut permit = session.acquire().unwrap();
        let result = {
            let _scope = CudaInFlightScope::new(permit.recovery_handle());
            let input = DeviceAllocation::from_host_vec(
                vec![E::one()],
                Some(permit.consumer_stream().clone()),
                Some(permit.pool()),
            )
            .unwrap();
            let output = DeviceAllocation::<E>::alloc_async_from_pool(
                1,
                permit.consumer_stream().clone(),
                permit.pool(),
            )
            .unwrap();
            cuda_check(unsafe {
                reduce_uniform_lanes(
                    input.as_ptr().cast(),
                    1,
                    u32::MAX,
                    2,
                    std::ptr::null_mut(),
                    output.as_mut_ptr().cast(),
                    permit.consumer_stream().as_raw(),
                )
            })
        };
        assert!(result.is_err());
        permit.retire_resources(RetirementOrder::RecoverProducer).unwrap();
        assert!(permit.recovery_synchronized());
        assert!(session.is_poisoned());
        assert!(session.acquire().is_err());
    }
}

pub fn get_pair_sum_temp_storage_bytes(len: usize) -> crate::cudart::error::CudaResult<usize> {
    let mut bytes = 0;
    crate::cudart::error::cuda_check(unsafe { pair_sum_scratch(len, &mut bytes) })?;
    Ok(bytes)
}

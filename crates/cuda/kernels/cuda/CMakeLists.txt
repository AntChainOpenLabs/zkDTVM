cmake_minimum_required(VERSION 3.18)

project(zkdtvm-gpu LANGUAGES CUDA)

# WHIR PCS CUDA operations
set(GPU_OPS_SOURCES
    open/compact.cu
    open/mult_poly.cu
    ntt_mle.cu
    blake3.cu
    blake3_witness.cu
    cpu_witness.cu
    keccak_witness.cu
    blake2f_witness.cu
    ram_witness.cu
    matrix_utils.cu
    matrix_rows.cu
    open/terminal.cu
    open/twist.cu
    open/stack.cu
    open/iopp.cu
    sumcheck/eq_poly.cu
    sum.cu
)

add_library(
    zkdtvm-gpu STATIC
    ${GPU_OPS_SOURCES}
)
target_include_directories(zkdtvm-gpu
    PRIVATE 
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${NATIVE_BLAKE_LAYOUT_DIR}
)

set_target_properties(zkdtvm-gpu PROPERTIES CUDA_STANDARD 17)
set_target_properties(zkdtvm-gpu PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
set_target_properties(zkdtvm-gpu PROPERTIES CUDA_RESOLVE_DEVICE_SYMBOLS ON)
target_compile_options(zkdtvm-gpu PRIVATE --expt-relaxed-constexpr)
target_compile_options(zkdtvm-gpu PRIVATE -fPIC)

install(TARGETS zkdtvm-gpu DESTINATION .)

# Test-only kernels are kept out of the production archive. Enable explicitly when
# running `cuda-kernels` unit tests that link `zkdtvm-gpu-test`.
option(ZKDTVM_BUILD_CUDA_TESTS "Build CUDA test archive zkdtvm-gpu-test" OFF)
if(ZKDTVM_BUILD_CUDA_TESTS)
    add_library(zkdtvm-gpu-test STATIC test_field.cu)
    target_include_directories(zkdtvm-gpu-test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    set_target_properties(zkdtvm-gpu-test PROPERTIES CUDA_STANDARD 17)
    set_target_properties(zkdtvm-gpu-test PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
    set_target_properties(zkdtvm-gpu-test PROPERTIES CUDA_RESOLVE_DEVICE_SYMBOLS ON)
    target_compile_options(zkdtvm-gpu-test PRIVATE --expt-relaxed-constexpr -fPIC)
    install(TARGETS zkdtvm-gpu-test DESTINATION .)
endif()

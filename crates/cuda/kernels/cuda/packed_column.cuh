// Included by NVCC and embedded verbatim in the header-free NVRTC source.
struct PackedColumnFormat { size_t offset; unsigned bytes, kind; };
static_assert(sizeof(PackedColumnFormat) == 16 && alignof(PackedColumnFormat) == 8);
static_assert(PackedColumnFormat{0, 1, 2}.bytes == 1 && PackedColumnFormat{0, 1, 2}.kind == 2);


typedef unsigned int uint32_t;
typedef unsigned short uint16_t;
typedef unsigned long long uint64_t;
#define DEVICE_FORCEINLINE __device__ __forceinline__
#define QUINTIC_PRODUCT_INLINE __device__ __noinline__

namespace ptx {
__device__ __forceinline__ uint32_t mul_lo(uint32_t x, uint32_t y) {
    uint32_t r; asm("mul.lo.u32 %0, %1, %2;" : "=r"(r) : "r"(x), "r"(y)); return r;
}
__device__ __forceinline__ uint32_t mul_hi(uint32_t x, uint32_t y) {
    uint32_t r; asm("mul.hi.u32 %0, %1, %2;" : "=r"(r) : "r"(x), "r"(y)); return r;
}
__device__ __forceinline__ uint32_t mad_lo_cc(uint32_t x, uint32_t y, uint32_t z) {
    uint32_t r; asm volatile("mad.lo.cc.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(x), "r"(y), "r"(z)); return r;
}
__device__ __forceinline__ uint32_t madc_hi(uint32_t x, uint32_t y, uint32_t z) {
    uint32_t r; asm volatile("madc.hi.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(x), "r"(y), "r"(z)); return r;
}
}

struct Field {
    unsigned val;
    // Must stay synchronized with `cuda/field_config.cuh` (`field_config::*`)
    // and `whir::koalabear::KoalaBear` (p = 2^31 - 2^24 + 1).
    static constexpr unsigned P = 0x7f000001u;
    static constexpr unsigned MONTY_MU = 0x7effffffu;
    static constexpr unsigned R2 = 0x17f7efe4u;
    static_assert(P == 0x7f000001u, "KoalaBear modulus P mismatch");
    static_assert(P * MONTY_MU == 0xffffffffu, "KoalaBear MONTY_MU mismatch (-P^-1 mod 2^32)");
    static_assert(
        static_cast<unsigned>(((((uint64_t)1u << 32) % P) * ((((uint64_t)1u << 32) % P))) % P) == R2,
        "KoalaBear R2 mismatch (2^64 mod P)"
    );
    static DEVICE_FORCEINLINE constexpr unsigned get_p() { return P; }
    Field() = default;
    __device__ __forceinline__ constexpr Field(unsigned v) : val(v) {}
    static __device__ __forceinline__ constexpr Field from_u32_static(uint32_t x) {
        return Field(static_cast<unsigned>(((uint64_t)x << 32) % (uint64_t)P));
    }
    static __device__ __forceinline__ Field from_u32_dynamic(uint32_t x) {
        return Field(x) * Field(R2);
    }
    static __device__ __forceinline__ constexpr Field zero() { return Field(0u); }
    static __device__ __forceinline__ constexpr Field one() { return from_u32_static(1u); }
    static __device__ __forceinline__ Field reduce_once(unsigned v) {
        const unsigned reduced = v - P;
        return Field(v < reduced ? v : reduced);
    }
    __device__ __forceinline__ Field operator+(const Field &o) const {
        return reduce_once(val + o.val);
    }
    __device__ __forceinline__ Field operator-(const Field &o) const {
        const unsigned difference = val - o.val;
        const unsigned corrected = difference + P;
        return Field(difference < corrected ? difference : corrected);
    }
    __device__ __forceinline__ Field operator*(const Field &o) const {
        const unsigned x0 = ptx::mul_lo(val, o.val);
        const unsigned x1 = ptx::mul_hi(val, o.val);
        const unsigned t = ptx::mul_lo(x0, MONTY_MU);
        const unsigned r0 = ptx::mad_lo_cc(t, P, x0);
        (void)r0;
        const unsigned r1 = ptx::madc_hi(t, P, x1);
        return reduce_once(r1);
    }
    static DEVICE_FORCEINLINE Field monty_reduce(uint64_t x) {
        const unsigned x0 = x;
        const unsigned x1 = x >> 32;
        const unsigned t = ptx::mul_lo(x0, MONTY_MU);
        const unsigned r0 = ptx::mad_lo_cc(t, P, x0);
        (void)r0;
        return reduce_once(ptx::madc_hi(t, P, x1));
    }
    __device__ __forceinline__ Field dbl() const { return (*this) + (*this); }
    __device__ __forceinline__ Field sqr() const { return (*this) * (*this); }
    __device__ __forceinline__ Field neg() const { return val == 0u ? Field(0u) : Field(P - val); }
};

struct QuinticExt {
    Field bases[5];
    QuinticExt() = default;
    __device__ __forceinline__ constexpr QuinticExt(const Field &a)
        : bases{a, Field::zero(), Field::zero(), Field::zero(), Field::zero()} {}
    __device__ __forceinline__ constexpr QuinticExt(const Field &a, const Field &b, const Field &c, const Field &d, const Field &e)
        : bases{a, b, c, d, e} {}
    static __device__ __forceinline__ constexpr QuinticExt zero() { return QuinticExt(Field::zero()); }
    friend QEXT_INLINE QuinticExt operator+(QuinticExt a, QuinticExt b) {
        return QuinticExt(a.bases[0]+b.bases[0], a.bases[1]+b.bases[1], a.bases[2]+b.bases[2], a.bases[3]+b.bases[3], a.bases[4]+b.bases[4]);
    }
    friend QEXT_INLINE QuinticExt operator-(QuinticExt a, QuinticExt b) {
        return QuinticExt(a.bases[0]-b.bases[0], a.bases[1]-b.bases[1], a.bases[2]-b.bases[2], a.bases[3]-b.bases[3], a.bases[4]-b.bases[4]);
    }
    DEVICE_FORCEINLINE QuinticExt neg() const {
        return QuinticExt(bases[0].neg(), bases[1].neg(), bases[2].neg(), bases[3].neg(), bases[4].neg());
    }
    DEVICE_FORCEINLINE QuinticExt mul_base(Field s) const {
        return QuinticExt(bases[0]*s, bases[1]*s, bases[2]*s, bases[3]*s, bases[4]*s);
    }

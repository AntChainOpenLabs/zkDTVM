#pragma once
#include "common.cuh"
#include "field_config.cuh"
#include "ptx.cuh"
namespace field
{
    class Field
    {
    public:
        unsigned val;
        Field() = default;
        __host__ __device__ constexpr Field(unsigned _val) : val(_val){};
        __host__ __device__ constexpr Field(const Field &other) : val(other.val){};
        ~Field() = default;
        static DEVICE_FORCEINLINE constexpr unsigned get_two_adicity()
        {
            return field_config::TWO_ADICITY;
        }
        static DEVICE_FORCEINLINE constexpr unsigned get_p()
        {
            return field_config::P;
        }
        static DEVICE_FORCEINLINE constexpr unsigned get_monty_mu()
        {
            return field_config::MONTY_MU;
        }
        static DEVICE_FORCEINLINE constexpr unsigned get_monty_bit()
        {
            return field_config::MONTY_BITS;
        }
        static DEVICE_FORCEINLINE constexpr unsigned get_r2()
        {
            return field_config::R2;
        }
        static DEVICE_FORCEINLINE unsigned reduce_once(unsigned x)
        {
            const unsigned reduced = x - get_p();
            return x < reduced ? x : reduced;
        }
        static DEVICE_FORCEINLINE Field from_u32_dynamic(uint32_t x)
        {
            return Field(x) * Field(get_r2());
        }
        // only used to initialize compile-time constant expression. for run-time variable use from_u32_dynamic which is faster.
        static DEVICE_FORCEINLINE constexpr Field from_u32_static(uint32_t x)
        {
            const uint64_t temp = ((uint64_t)x << get_monty_bit());
            const uint64_t p = get_p();
            return Field(temp % p);
        }
        DEVICE_FORCEINLINE unsigned to_u32() const
        {
            const unsigned x0 = this->val;
            const unsigned t = ptx::mul_lo(x0, get_monty_mu());
            // we don't need r0 ,we need carray, (carray == 1) <==> (x0 != 0),
            // but add_cc is slower than mad_lo_cc, why?
            const unsigned r0 = ptx::mad_lo_cc(t, get_p(), x0);
            const unsigned r1 = ptx::madc_hi(t, get_p(), 0);
            return reduce_once(r1);
        }
        static DEVICE_FORCEINLINE constexpr Field zero()
        {
            return Field(0);
        };
        static DEVICE_FORCEINLINE constexpr Field one()
        {
            return Field::from_u32_static(1);
        };
        static DEVICE_FORCEINLINE constexpr Field two()
        {
            return Field::from_u32_static(2);
        };
        static DEVICE_FORCEINLINE constexpr Field two_adic_generator()
        {
            return Field::from_u32_static(field_config::TWO_ADIC_GENERATOR);
        };


        DEVICE_FORCEINLINE Field operator+(const Field &other) const
        {
            // Canonical operands sum below 2p, which fits in one word.
            return reduce_once(this->val + other.val);
        }
        DEVICE_FORCEINLINE Field operator-(const Field &other) const
        {
            const unsigned diff = this->val - other.val;
            const unsigned corrected = diff + get_p();
            return diff < corrected ? diff : corrected;
        }
        DEVICE_FORCEINLINE Field operator*(const Field &other) const
        {
            const unsigned x0 = ptx::mul_lo(this->val, other.val);
            const unsigned x1 = ptx::mul_hi(this->val, other.val);
            const unsigned t = ptx::mul_lo(x0, get_monty_mu());
            // we don't need r0 ,we need carray, (carray == 1) <==> (x0 != 0),
            // but add_cc is slower than mad_lo_cc, why?
            const unsigned r0 = ptx::mad_lo_cc(t, get_p(), x0);
            const unsigned r1 = ptx::madc_hi(t, get_p(), x1);
            return reduce_once(r1);
        }
        static DEVICE_FORCEINLINE Field monty_reduce(uint64_t x)
        {
            const unsigned x0 = x;
            const unsigned x1 = x >> 32;
            const unsigned t = ptx::mul_lo(x0, get_monty_mu());
            const unsigned r0 = ptx::mad_lo_cc(t, get_p(), x0);
            const unsigned r1 = ptx::madc_hi(t, get_p(), x1);
            return reduce_once(r1);
        }
        DEVICE_FORCEINLINE bool is_zero() const
        {
            return this->val == 0;
        }
        DEVICE_FORCEINLINE Field dbl() const
        {
            return (*this) + (*this);
        }
        DEVICE_FORCEINLINE Field sqr() const
        {
            return (*this) * (*this);
        }
        DEVICE_FORCEINLINE Field neg() const
        {
            return this->val == 0 ? this->val : get_p() - this->val;
        }
        DEVICE_FORCEINLINE Field exp_power_of_2(unsigned power_log) const
        {
            Field ret = *this;
            for (unsigned i = 0; i < power_log; i++)
                ret = ret.sqr();
            return ret;
        }
        DEVICE_FORCEINLINE Field exp_u32(unsigned power) const
        {
            Field ret = one();
            Field cur{*this};
            for (unsigned power_shift = power; power_shift != 0; power_shift >>= 1)
            {
                const unsigned flag = power_shift & 1;
                if (flag == 1)
                    ret = ret * cur;
                cur = cur.sqr();
            }
            return ret;
        }
        // easy to check zero
        DEVICE_FORCEINLINE Field inverse() const
        {
            const Field p1 = *this;
            const Field p10 = p1.sqr();
            const Field p11 = p10 * p1;
            const Field p1100 = p11.exp_power_of_2(2);
            const Field p1111 = p1100 * p11;
            const Field p110000 = p1100.exp_power_of_2(2);
            const Field p111111 = p110000 * p1111;
            const Field p1111110000 = p111111.exp_power_of_2(4);
            const Field p1111111111 = p1111110000 * p1111;
            const Field p11111101111 = p1111111111 * p1111110000;
            const Field p111111011110000000000 = p11111101111.exp_power_of_2(10);
            const Field p111111011111111111111 = p111111011110000000000 * p1111111111;
            const Field p1111110111111111111110000000000 = p111111011111111111111.exp_power_of_2(10);
            const Field p1111110111111111111111111111111 = p1111110111111111111110000000000 * p1111111111;
            return p1111110111111111111111111111111;
        }
        DEVICE_FORCEINLINE Field operator/(const Field &other) const
        {
            return (*this) * other.inverse();
        }
    };

    class QuinticExt
    {
    public:
        Field bases[5];
        QuinticExt() = default;
        QuinticExt(const QuinticExt &other) = default;
        ~QuinticExt() = default;
        __host__ __device__ constexpr QuinticExt(const Field &a) : bases{a} {};
        __host__ __device__ constexpr QuinticExt(const Field &a, const Field &b, const Field &c, const Field &d,
                                                 const Field &e)
            : bases{a, b, c, d, e} {};
        static DEVICE_FORCEINLINE QuinticExt zero()
        {
            return QuinticExt{Field::zero()};
        }
        static DEVICE_FORCEINLINE QuinticExt one()
        {
            return QuinticExt{Field::one()};
        }
        static DEVICE_FORCEINLINE QuinticExt from_u32_dynamic(uint32_t x)
        {
            return QuinticExt{Field::from_u32_dynamic(x)};
        }
        DEVICE_FORCEINLINE QuinticExt operator+(const QuinticExt &other) const
        {
            QuinticExt res;
#pragma unroll
            for (unsigned i = 0; i < 5; i++)
                res.bases[i] = this->bases[i] + other.bases[i];
            return res;
        }
        DEVICE_FORCEINLINE QuinticExt operator-(const QuinticExt &other) const
        {
            QuinticExt res;
#pragma unroll
            for (unsigned i = 0; i < 5; i++)
                res.bases[i] = this->bases[i] - other.bases[i];
            return res;
        }
        DEVICE_FORCEINLINE QuinticExt neg() const
        {
            QuinticExt res;
#pragma unroll
            for (unsigned i = 0; i < 5; i++)
                res.bases[i] = this->bases[i].neg();
            return res;
        }
        DEVICE_FORCEINLINE bool is_zero() const
        {
            return this->bases[0].is_zero() && this->bases[1].is_zero() && this->bases[2].is_zero() &&
                   this->bases[3].is_zero() && this->bases[4].is_zero();
        }
#define QUINTIC_PRODUCT_INLINE DEVICE_FORCEINLINE
#include "quintic_product.cuh"
#undef QUINTIC_PRODUCT_INLINE
        friend DEVICE_FORCEINLINE QuinticExt operator+(const Field &a, const QuinticExt &b)
        {
            return QuinticExt{a + b.bases[0], b.bases[1], b.bases[2], b.bases[3], b.bases[4]};
        }
        friend DEVICE_FORCEINLINE QuinticExt operator+(const QuinticExt &a, const Field &b)
        {
            return QuinticExt{a.bases[0] + b, a.bases[1], a.bases[2], a.bases[3], a.bases[4]};
        }
        friend DEVICE_FORCEINLINE QuinticExt operator-(const Field &a, const QuinticExt &b)
        {
            return QuinticExt{
                a - b.bases[0],
                b.bases[1].neg(),
                b.bases[2].neg(),
                b.bases[3].neg(),
                b.bases[4].neg()};
        }
        friend DEVICE_FORCEINLINE QuinticExt operator-(const QuinticExt &a, const Field &b)
        {
            return QuinticExt{a.bases[0] - b, a.bases[1], a.bases[2], a.bases[3], a.bases[4]};
        }
        friend DEVICE_FORCEINLINE QuinticExt operator*(const Field &a, const QuinticExt &b)
        {
            return b.mul_base(a);
        }
        friend DEVICE_FORCEINLINE QuinticExt operator*(const QuinticExt &a, const Field &b)
        {
            return a.mul_base(b);
        }
        static DEVICE_FORCEINLINE constexpr uint32_t frobenius_basis(unsigned row, unsigned col)
        {
            switch (row * 5 + col)
            {
            case 0:
                return 1576402667;
            case 1:
                return 1173144480;
            case 2:
                return 1567662457;
            case 3:
                return 1206866823;
            case 4:
                return 2428146;
            case 5:
                return 1680345488;
            case 6:
                return 1381986;
            case 7:
                return 615237464;
            case 8:
                return 1380104858;
            case 9:
                return 295431824;
            case 10:
                return 441230756;
            case 11:
                return 323126830;
            case 12:
                return 704986542;
            case 13:
                return 1445620072;
            case 14:
                return 503505220;
            case 15:
                return 1364444097;
            case 16:
                return 1144738982;
            case 17:
                return 2008416047;
            case 18:
                return 143367062;
            case 19:
                return 1027410849;
            default:
                return 0;
            }
        }
        template<bool Squared>
        static DEVICE_FORCEINLINE constexpr Field frobenius_coeff(unsigned row, unsigned col)
        {
            if constexpr (!Squared)
                return Field::from_u32_static(frobenius_basis(row, col));

            // The constant basis vector is fixed. Compose the other four
            // rows over the same base field before converting to Montgomery.
            uint64_t coeff = col == 0 ? frobenius_basis(row, 0) : 0;
            for (unsigned i = 0; i < 4; ++i)
            {
                coeff += uint64_t(frobenius_basis(row, i + 1)) * frobenius_basis(i, col);
                coeff %= Field::get_p();
            }
            return Field::from_u32_static(uint32_t(coeff));
        }

        static DEVICE_FORCEINLINE Field dot4(const Field a0, const Field a1, const Field a2, const Field a3,
                                             const Field b0, const Field b1, const Field b2, const Field b3)
        {
            constexpr uint64_t p_radix = uint64_t(Field::get_p()) << Field::get_monty_bit();
            static_assert(Field::get_p() < 0x80000000u);
            const uint64_t sum = uint64_t(a0.val) * b0.val + uint64_t(a1.val) * b1.val
                               + uint64_t(a2.val) * b2.val + uint64_t(a3.val) * b3.val;
            // Each raw product is below p^2. Their sum fits in 64 bits and
            // is below 2*p*R. Subtracting p*R preserves the Montgomery residue.
            return Field::monty_reduce(sum >= p_radix ? sum - p_radix : sum);
        }

        template<bool Squared, unsigned Column>
        DEVICE_FORCEINLINE Field frobenius_column() const
        {
            constexpr Field c0 = frobenius_coeff<Squared>(0, Column);
            constexpr Field c1 = frobenius_coeff<Squared>(1, Column);
            constexpr Field c2 = frobenius_coeff<Squared>(2, Column);
            constexpr Field c3 = frobenius_coeff<Squared>(3, Column);
            return dot4(bases[1], bases[2], bases[3], bases[4], c0, c1, c2, c3);
        }

        template<bool Squared = false>
        DEVICE_FORCEINLINE QuinticExt frobenius() const
        {
            return QuinticExt{
                bases[0] + frobenius_column<Squared, 0>(), frobenius_column<Squared, 1>(),
                frobenius_column<Squared, 2>(), frobenius_column<Squared, 3>(), frobenius_column<Squared, 4>()};
        }
        DEVICE_FORCEINLINE Field compute_norm_with_prod_conj(const QuinticExt &prod_conj) const
        {
            const auto &__restrict__ a = this->bases;
            const auto &__restrict__ b = prod_conj.bases;
            const Field c0 = a[0] * b[0];
            const Field c5 = dot4(a[1], a[2], a[3], a[4], b[4], b[3], b[2], b[1]);
            const Field c8 = a[4] * b[4];
            return c0 + c5 - c8;
        }
        DEVICE_FORCEINLINE QuinticExt frobenius_inv() const
        {
            if (this->is_zero())
                return QuinticExt::zero();

            const QuinticExt a_exp_p = this->frobenius();
            const QuinticExt a_exp_p_plus_p2 = ((*this) * a_exp_p).frobenius();
            const QuinticExt prod_conj = a_exp_p_plus_p2 * a_exp_p_plus_p2.frobenius<true>();
            const Field norm = this->compute_norm_with_prod_conj(prod_conj);
            return prod_conj.mul_base(norm.inverse());
        }
        DEVICE_FORCEINLINE QuinticExt inverse() const
        {
            return this->frobenius_inv();
        }
        DEVICE_FORCEINLINE QuinticExt operator/(const QuinticExt &other) const
        {
            return (*this) * other.inverse();
        }
        DEVICE_FORCEINLINE QuinticExt mul_base(const Field &other) const
        {
            QuinticExt res{};
#pragma unroll
            for (unsigned i = 0; i < 5; i++)
                res.bases[i] = this->bases[i] * other;
            return res;
        }
    };

} // namespace field

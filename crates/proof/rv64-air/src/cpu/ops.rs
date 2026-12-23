//! CPU instruction residuals. All selectors in the lookup keys themselves
//! are affine. Products that choose a byte operation bind the raw active field.
use super::Row;
use p3_field::AbstractField;

fn bit<T: AbstractField>(value: T) -> T {
    value.clone() * (value - T::one())
}

impl<T: AbstractField> Row<T> {
    pub(super) fn add_family(&self) -> T {
        self.registers.reads[2].enabled()
            - self.is_cmp.clone()
            - self.is_branch.clone()
            - self.is_static.clone()
            - self.is_jalr.clone()
            - self.is_ext.clone()
            - self.is_ecall.clone()
            - self.is_mem.clone()
    }

    pub(super) fn ordered_compare(&self) -> T {
        self.is_cmp.clone() + self.is_branch.clone() - self.is_eq.clone()
    }

    pub(super) fn word_access(&self) -> T {
        self.is_mem.clone() - self.is_byte.clone() - self.is_half.clone() - self.is_double.clone()
    }

    pub(super) fn eval_arithmetic_and_compare(&self, mut emit: impl FnMut(T)) {
        let add = self.add_family();
        let full = add.clone() - self.word_add.clone();
        let sign = &self.scratch[4];
        // Arithmetic result limbs before W sign extension.
        let output = [
            self.byte_a.a1.clone(),
            self.byte_b.a1.clone() + T::from_canonical_u16(32768) * sign.clone(),
            self.effect[0].clone(),
            self.effect[1].clone(),
        ];
        let jalr_target = [
            T::from_canonical_u8(4) * self.byte_a.a1.clone() + sign.clone(),
            self.byte_b.a1.clone(),
            T::zero(),
            T::zero(),
        ];
        // Scratch 4 is sign, JALR bit zero or memory offset bit one.
        let uses_bit = self.word_add.clone() + self.is_jalr.clone() + self.is_mem.clone();
        emit(sign.clone() * (full.clone() + uses_bit * (sign.clone() - T::one())));

        let e = &self.effect;
        let equal = [&e[0], &self.scratch[4], &self.scratch[5], &self.scratch[6]];
        let active = self.is_cmp.clone() + self.is_branch.clone();
        let [first, second, destination] = &self.registers.reads;
        let differences: [T; 4] = core::array::from_fn(|i| {
            self.is_cmp.clone() * (first.word[i].clone() - second.word[i].clone())
                + self.is_branch.clone() * (destination.word[i].clone() - first.word[i].clone())
        });
        let mut carry_in = T::zero();
        for i in 0..4 {
            let arithmetic = if i < 2 { &add } else { &full };
            let carry = &self.scratch[i];
            let left = &self.registers.reads[0].word[i];
            let sum = left.clone() + self.registers.reads[1].word[i].clone() + carry_in
                - T::from_canonical_u32(65536) * carry.clone();
            // ROM disjoins both comparison classes from all carry users.
            // A W instruction leaves the upper two carry limbs unused.
            let enabled = arithmetic.clone() + self.is_mem.clone() + self.is_jalr.clone();
            emit(
                carry.clone() * (enabled * (carry.clone() - T::one()) + differences[i].clone())
                    - active.clone() * (T::one() - equal[i].clone()),
            );
            // SUB changes the carry into a borrow by reversing left - output.
            let sub = self.sub_or_invert.clone() * (output[i].clone() - left.clone());
            let mut residual = arithmetic.clone()
                * (sum.clone() - output[i].clone() + sub.double())
                + self.is_jalr.clone() * (sum.clone() - jalr_target[i].clone());
            // The low RAM sum defines offset bit zero in the memory constraints.
            if i > 0 {
                let addr = if i == 3 { T::zero() } else { self.effect[i + 1].clone() };
                residual += self.is_mem.clone() * (sum - addr);
            }
            emit(residual + equal[i].clone() * differences[i].clone());

            carry_in = carry.clone();
        }
        let top = &self.cmp_signed_hi;
        let ordered = self.ordered_compare();
        emit(
            top.clone() - ordered.clone() * self.is_signed.clone() * (T::one() - equal[3].clone()),
        );

        emit(active.clone() * (e[5].clone() - equal[3].clone() * equal[2].clone()));
        emit(active.clone() * (e[6].clone() - e[5].clone() * equal[1].clone()));
        emit(active.clone() * (e[11].clone() - e[6].clone() * equal[0].clone()));
        // The first port is X for SLT and Y for branches. Their difference
        // always has orientation X - Y, including when all limbs agree.
        let pick = |v: &[T; 4]| {
            v[3].clone()
                + equal[3].clone() * (v[2].clone() - v[3].clone())
                + e[5].clone() * (v[1].clone() - v[2].clone())
                + e[6].clone() * (v[0].clone() - v[1].clone())
        };
        let (x, y, lt) = (&e[2], &e[3], &e[4]);
        emit(
            self.is_cmp.clone() * x.clone() + self.is_branch.clone() * y.clone()
                - active.clone() * pick(&first.word),
        );
        let distance = x.clone() - y.clone();
        let selected = lt.clone() * distance.clone();
        // Prefixes include the corresponding equality, so each omitted
        // prefix times its own difference vanishes, including off-path.
        let delta = differences[3].clone()
            + equal[3].clone() * differences[2].clone()
            + e[5].clone() * differences[1].clone()
            + e[6].clone() * differences[0].clone();
        emit(active * distance.clone() - delta);
        emit(ordered.clone() * bit(lt.clone()));
        emit(
            (ordered - top.clone())
                * (self.byte_a.a1.clone() + lt.clone() + selected.double() - distance),
        );

        // In the signed high-limb path, min/max use the claimed signed order.
        // Their sign bits select the two U15 checks.
        let (neg_min, neg_max, min, max) = (&e[7], &e[8], &e[9], &e[10]);
        emit(top.clone() * (min.clone() - y.clone() - selected));
        emit(top.clone() * (min.clone() + max.clone() - x.clone() - y.clone()));
        emit(top.clone() * bit(neg_min.clone()));
        emit(top.clone() * neg_max.clone() * (neg_max.clone() - neg_min.clone()));
        let spread = min.clone() - max.clone() - T::from_canonical_u16(32768);
        emit(top.clone() * (self.byte_a.a1.clone() - max.clone() - neg_min.clone() * spread));
        let same_sign = T::one() - neg_min.clone() + neg_max.clone();
        emit(
            top.clone()
                * (self.byte_b.a1.clone() - max.clone() + same_sign * (min.clone() + T::one())),
        );

        let taken = self.is_eq.clone() * e[11].clone()
            + (self.is_branch.clone() - self.is_eq.clone()) * lt.clone();
        let invert = &self.sub_or_invert;
        emit(
            self.is_branch.clone() * (e[12].clone() - invert.clone()) - taken.clone()
                + (invert.clone() * taken).double(),
        );
    }

    pub(super) fn eval_memory_constraints(&self, mut emit: impl FnMut(T)) {
        let byte = &self.is_byte;
        let half = &self.is_half;
        let word = self.word_access();
        let double = &self.is_double;
        let store = &self.is_store;
        let load = self.is_mem.clone() - store.clone();
        let q1 = &self.scratch[4];
        let q2 = &self.scratch[5];
        let shared = &self.scratch[6];
        let [left, right, source] = &self.registers.reads;
        let q0 = left.word[0].clone() + right.word[0].clone()
            - T::from_canonical_u32(65536) * self.scratch[0].clone()
            - self.effect[1].clone()
            - q1.double()
            - T::from_canonical_u8(4) * q2.clone();
        let before = &self.effect[5..9];
        let after = &self.effect[9..13];
        for offset_bit in [&q0, q2] {
            emit(self.is_mem.clone() * bit(offset_bit.clone()));
        }
        // On memory rows the offset bits are boolean. No alignment
        // violation can cancel another in a sum of at most three bits.
        emit(
            (half.clone() + word.clone() + double.clone()) * q0.clone()
                + (word.clone() + double.clone()) * q1.clone()
                + double.clone() * q2.clone(),
        );
        emit((byte.clone() + half.clone()) * (shared.clone() - q1.clone() * q2.clone()));
        let select = [
            T::one() - q1.clone() - q2.clone() + shared.clone(),
            q1.clone() - shared.clone(),
            q2.clone() - shared.clone(),
            shared.clone(),
        ];
        let differences: [T; 4] = core::array::from_fn(|i| after[i].clone() - before[i].clone());

        let old_half: T = select.iter().zip(before).map(|(w, v)| w.clone() * v.clone()).sum();
        let (a, b) = (&self.byte_a, &self.byte_b);
        let radix = T::from_canonical_u16(256);
        // LBU checks the selected and unselected byte independently. B is
        // data here, never a sign bit. LB and SB use the ByteMem receiver.
        let swapped = q0 * (b.a1.clone() - a.a1.clone());
        emit(
            byte.clone()
                * (a.a1.clone() + swapped.clone() + radix * (b.a1.clone() - swapped) - old_half),
        );
        let sigma = &b.a1;
        emit(
            sigma.clone()
                * ((half.clone() + word.clone()) * sigma.clone() + double.clone()
                    - self.is_mem.clone() * self.is_signed.clone()),
        );
        // Half/word rows share the signed 16-bit component Y; on a word row
        // S6 is the low halfword X instead of the product q1*q2.
        let y = a.a1.clone() + T::from_canonical_u16(32768) * sigma.clone();
        // A load must also preserve memory, independently of its width
        // constraint. SD uses the first root to canonicalize its old value.
        let sd = store.clone() * double.clone();
        let narrow = self.is_mem.clone() - double.clone();
        for i in 0..4 {
            let word_half = if i % 2 == 0 { shared } else { &y };
            let word_select = if i < 2 { T::one() - q2.clone() } else { q2.clone() };
            let mut old = load.clone() * differences[i].clone() + sd.clone() * before[i].clone();
            // Partial stores are disjoint from loads and double stores.
            if i == 0 {
                let src = &source.word[0];
                old += store.clone()
                    * (half.clone() * (y.clone() - src.clone())
                        + word.clone() * (shared.clone() - src.clone()));
            } else if i == 1 {
                old += store.clone() * word.clone() * (y.clone() - source.word[1].clone());
            }
            emit(old);
            emit(
                narrow.clone() * differences[i].clone()
                    - select[i].clone() * half.clone() * (y.clone() - before[i].clone())
                    - word.clone() * word_select * (word_half.clone() - before[i].clone())
                    + sd.clone() * (after[i].clone() - source.word[i].clone()),
            );
        }
    }

    pub(super) fn byte_layout(&self) -> (T, T, T) {
        let add = self.add_family();
        let a_u16 = add.clone() + self.ordered_compare() - self.cmp_signed_hi.clone();
        let b_active =
            add + self.is_jalr.clone() + self.cmp_signed_hi.clone() + self.is_byte.clone();
        let fifteen = T::from_canonical_u8(15);
        let aw = fifteen.clone() * (self.byte_a.active.clone() - a_u16)
            - self.is_jalr.clone()
            - T::from_canonical_u8(7) * (self.is_ecall.clone() + self.is_byte.clone());
        let bw = fifteen * (self.word_add.clone() + self.cmp_signed_hi.clone())
            + T::from_canonical_u8(8) * self.is_byte.clone();
        (b_active, aw, bw)
    }

    pub(super) fn eval_byte_constraints(&self, full: bool, mut emit: impl FnMut(T)) {
        emit(
            self.byte_a.active.clone()
                - self.add_family()
                - self.ordered_compare()
                - self.is_jalr.clone()
                - self.is_ecall.clone()
                - self.is_byte.clone()
                - self.is_signed.clone() * (self.is_half.clone() + self.word_access()),
        );
        if !full {
            let (ba, aw, bw) = self.byte_layout();
            emit(self.byte_b.active.clone() - ba);
            emit(self.byte_a.b.clone() - aw);
            emit(self.byte_b.b.clone() - bw);
            emit(self.byte_a.c.clone());
            emit(self.byte_b.c.clone());
        }
    }
}

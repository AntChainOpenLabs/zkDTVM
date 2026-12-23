use super::*;
use ::protocol::interaction::native_request::Relation;

/// One actual push-front node. Global unit-flow edges connect all offsets of
/// this call, so a large prefix can cross physical native packet boundaries.
#[repr(C)]
#[derive(Clone, Debug, AlignedBorrow)]
pub struct PrefixCols<T> {
    pub active: T,
    pub guest_step: [T; 2],
    pub offset: [T; 4],
    pub next: [T; 4],
    pub total: [T; 4],
    pub remaining: [T; 4],
    pub increment_carry: [T; 4],
    pub total_carry: [T; 4],
    pub length: [T; 4],
    pub before: [T; 16],
    pub after: [T; 16],
}
pub const PREFIX_WIDTH: usize = size_of::<PrefixCols<u8>>();
pub(super) fn add_constraints<AB: NativeAirBuilder, const N: usize>(
    b: &mut AB,
    lhs: &[AB::VarMaybeExt; N],
    rhs: &[AB::VarMaybeExt; N],
    result: &[AB::VarMaybeExt; N],
    carries: &[AB::VarMaybeExt; N],
    gate: AB::VarMaybeExt,
) {
    for i in 0..N {
        let carry = if i == 0 { c::<AB>(0) } else { carries[i - 1].clone() };
        b.assert_zero(carries[i].clone() * (carries[i].clone() - c::<AB>(1)));
        b.assert_zero(
            gate.clone()
                * (lhs[i].clone() + rhs[i].clone() + carry
                    - result[i].clone()
                    - c::<AB>(65536) * carries[i].clone()),
        );
    }
    b.assert_zero(carries[N - 1].clone());
}
pub(super) fn add_carries(left: u64, right: u64) -> [F; 4] {
    let mut carry = 0;
    core::array::from_fn(|i| {
        carry = (((left >> (16 * i)) & 65535) + ((right >> (16 * i)) & 65535) + carry) >> 16;
        F::from_canonical_u64(carry)
    })
}
#[derive(Clone, Copy)]
pub struct PrefixAir {
    pub buses: QueueBuses,
}
impl<F: Field> BaseAir<F> for PrefixAir {
    fn width(&self) -> usize {
        PREFIX_WIDTH
    }
}
impl<AB: NativeAirBuilder> NativeAir<AB> for PrefixAir {
    fn width(&self) -> usize {
        PREFIX_WIDTH
    }
    fn required_max_beta_power(&self) -> usize {
        70
    }
    fn build(&self, b: &mut AB) {
        let row = b.main().to_vec();
        let q: &PrefixCols<AB::VarMaybeExt> = row.as_slice().borrow();
        for value in prefix_ranges(q) {
            let d = range_denominator(b, value, 16);
            b.byte_lookup_opcodes(d, &[ByteOpcode::U16Range], q.active.clone(), true);
        }
        self.buses.compress(b, &q.length, &q.before, &q.after, q.active.clone());
        let edge = |offset, digest| {
            q.guest_step.iter().chain(&q.total).chain(offset).chain(digest).cloned().collect()
        };
        b.retain_request_pair(
            Relation::HintQueueEdge,
            edge(&q.next, &q.after),
            edge(&q.offset, &q.before),
            q.active.clone(),
            true,
        );
        b.assert_zero(q.active.clone() * (q.active.clone() - c::<AB>(1)));
        let one = [c::<AB>(1), c::<AB>(0), c::<AB>(0), c::<AB>(0)];
        add_constraints(b, &q.offset, &one, &q.next, &q.increment_carry, q.active.clone());
        add_constraints(b, &q.next, &q.remaining, &q.total, &q.total_carry, q.active.clone());
    }
}
fn prefix_ranges<T: Clone>(q: &PrefixCols<T>) -> impl Iterator<Item = T> + '_ {
    q.guest_step
        .iter()
        .chain(&q.offset)
        .chain(&q.next)
        .chain(&q.total)
        .chain(&q.remaining)
        .chain(&q.length)
        .chain(&q.before)
        .cloned()
}
pub struct Prefix {
    pub guest_step: u32,
    pub offset: u64,
    pub total: u64,
    pub length: u64,
    pub before: Digest,
    pub after: Digest,
}

impl PrefixAir {
    pub fn trace(
        &self,
        nodes: &[Prefix],
        bytes: &mut impl ByteRecord,
    ) -> Result<(CompressedMatrix<F>, Vec<QueueHash>), &'static str> {
        if nodes.len() > 1 << LOG_CAPACITY {
            return Err("Input prefix capacity");
        }
        let mut values = vec![F::zero(); nodes.len() * PREFIX_WIDTH];
        let mut hashes = Vec::new();
        for (row, node) in values.chunks_exact_mut(PREFIX_WIDTH).zip(nodes) {
            let next = node.offset.checked_add(1).ok_or("Input prefix offset overflow")?;
            let remaining = node.total.checked_sub(next).ok_or("Input prefix exceeds total")?;
            let q: &mut PrefixCols<F> = row.borrow_mut();
            q.active = F::one();
            q.guest_step = limbs(node.guest_step);
            q.offset = prover_core::schema::manifest::tree::integer(node.offset);
            q.next = prover_core::schema::manifest::tree::integer(next);
            q.total = prover_core::schema::manifest::tree::integer(node.total);
            q.remaining = prover_core::schema::manifest::tree::integer(remaining);
            q.increment_carry = add_carries(node.offset, 1);
            q.total_carry = add_carries(next, remaining);
            q.length = prover_core::schema::manifest::tree::integer(node.length);
            q.before = node.before;
            q.after = node.after;
            for value in prefix_ranges(q) {
                bytes.add_u16_range_check(value.as_u32() as u16);
            }
            hashes.push(QueueHash { length: node.length, tail: node.before });
        }
        Ok((
            CompressedMatrix::new(
                RowMajorMatrix::new(values, PREFIX_WIDTH),
                PaddingRow::Zero { width: PREFIX_WIDTH },
                nodes.len().max(1).next_power_of_two(),
            ),
            hashes,
        ))
    }
}

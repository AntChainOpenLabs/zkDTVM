fn difference<F: Field>(a: u64, b: u64) -> [F; 3] {
    let mut values = [F::zero(); 3];
    for (i, v) in values.iter_mut().enumerate() {
        let d = F::from_canonical_u16((a >> (16 * i)) as u16)
            - F::from_canonical_u16((b >> (16 * i)) as u16);
        if let Some(inv) = d.try_inverse() {
            *v = inv;
            break;
        }
    }
    values
}

pub(super) fn packed_widths(kind: Kind) -> Result<Vec<u8>, &'static str> {
    let mut widths = vec![1; width(kind)];
    let (head, rest) = widths.split_at_mut(size_of::<Header<u8>>());
    head.fill(2);
    let h: &mut Header<u8> = head.borrow_mut();
    h.active = 1;
    h.different.fill(4);
    match kind {
        Kind::ShortShift => shift::short_widths(rest),
        Kind::Shift256 => shift::full_widths(rest),
        Kind::ProjectedDivRem => divrem::projection_widths(rest),
        Kind::Uint256DivRem => divrem::full_widths(rest),
        _ => return Err("unsupported packed shift/division"),
    }
    Ok(widths)
}

impl Header<F> {
    fn fill(&mut self, call: &Call, memory: bool, bytes: &mut ByteCounts) {
        self.active = F::one();
        self.step = limbs(call.step.into());
        self.dst.fill(call.dst, bytes);
        if memory {
            self.src.fill(call.src, bytes);
            self.different = difference(call.dst, call.src);
        }
    }
}
pub(super) fn fill(row: &mut [F], call: &Call, bytes: &mut ByteCounts) -> Result<(), &'static str> {
    match call.kind {
        Kind::Shift256 | Kind::ShortShift => shift::fill(row, call, bytes),
        Kind::Uint256DivRem | Kind::ProjectedDivRem => divrem::fill(row, call, bytes),
        _ => return Err("expected shift or division profile"),
    }
    Ok(())
}

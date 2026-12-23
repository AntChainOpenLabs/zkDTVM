pub struct Call {
    pub(crate) kind: Kind,
    pub(crate) step: u32,
    pub(crate) code: SyscallCode,
    pub(crate) immediate: u16,
    pub(crate) dst: u64,
    pub(crate) src: u64,
    pub(crate) words: Vec<u32>,
    pub(crate) effects: Vec<CellEffect>,
}

impl Call {
    pub fn from_division(
        step: u32,
        code: SyscallCode,
        immediate: u16,
        dst: u64,
        src: u64,
        result: &[u32; 16],
        mut read_cell: impl FnMut(u64) -> u64,
    ) -> Result<Self, &'static str> {
        super::shift_div::new(step, code, immediate, dst, src, Some(result), &mut read_cell)
    }

    pub fn new(
        step: u32,
        code: SyscallCode,
        immediate: u16,
        dst: u64,
        src: u64,
        mut read_cell: impl FnMut(u64) -> u64,
    ) -> Result<Self, &'static str> {
        if abi::syscalls::Shift256::from_code(code as u32).is_some()
            || matches!(code, SyscallCode::UINT256_DIVREM | SyscallCode::UINT256_ADDMOD)
        {
            return super::shift_div::new(step, code, immediate, dst, src, None, &mut read_cell);
        }
        if code == SyscallCode::UINT256_MUL_LO {
            return super::mul_lo::call(step, code, immediate, dst, src, &mut read_cell);
        }
        let op = Aligned256::from_code(code as u32).ok_or("unsupported RV64 fixed operation")?;
        let kind = Kind::of_event_code(code as u32).unwrap();
        let unary = op == Aligned256::IsZero;
        if immediate != 0
            || op == Aligned256::Swap
            || !dst.is_multiple_of(32)
            || !src.is_multiple_of(32)
            || (unary && src != 0)
            || (!unary && src == dst)
        {
            return Err("invalid RV64 aligned operands");
        }
        span::check_span(dst, 32)?;
        if !unary {
            span::check_span(src, 32)?;
        }
        let cells = |p: u64, read: &mut dyn FnMut(u64) -> u64| {
            core::array::from_fn::<_, 4, _>(|i| read(p + 8 * i as u64))
        };
        let x = cells(dst, &mut read_cell);
        let y = if unary { [0; 4] } else { cells(src, &mut read_cell) };
        let split = |v: [u64; 4]| core::array::from_fn(|i| (v[i / 2] >> (32 * (i % 2))) as u32);
        let (lhs, rhs) = (split(x), split(y));
        let out = op.destination(&lhs, &rhs);
        let mut effects = Vec::with_capacity(if unary { 4 } else { 8 });
        if !unary {
            for (i, &v) in y.iter().enumerate() {
                effects.push(CellEffect {
                    address: src + 8 * i as u64,
                    step,
                    site: i as u16,
                    write_kind: WriteKind::Read,
                    before: v,
                    after: v,
                });
            }
        }
        for (i, &v) in x.iter().enumerate() {
            effects.push(CellEffect {
                address: dst + 8 * i as u64,
                step,
                site: effects.len() as u16,
                write_kind: WriteKind::SubWrite,
                before: v,
                after: u64::from(out[2 * i]) | (u64::from(out[2 * i + 1]) << 32),
            });
        }
        let words = rhs.into_iter().chain([0]).chain(lhs).collect();
        Ok(Self { kind, step, code, immediate, dst, src, words, effects })
    }
    pub fn aligned_record(&self) -> Result<rv64::witness::AlignedRecord, &'static str> {
        Ok(rv64::witness::AlignedRecord {
            dst: self.dst,
            src: self.src,
            step: self.step,
            code: self.code as u32,
            words: self
                .words
                .as_slice()
                .try_into()
                .map_err(|_| "invalid aligned operand snapshot")?,
        })
    }
    pub fn kind(&self) -> Kind {
        self.kind
    }
    pub fn effects(&self) -> &[CellEffect] {
        &self.effects
    }
    pub fn owned_bytes(&self) -> usize {
        self.words.capacity() * size_of::<u32>() + self.effects.capacity() * size_of::<CellEffect>()
    }
}

pub fn packed_trace(
    kind: Kind,
    calls: &[Call],
    owner: Option<&PlaneOwner>,
) -> Result<(HostTrace, ByteCounts), &'static str> {
    if !matches!(
        kind,
        Kind::ShortShift
            | Kind::ProjectedDivRem
            | Kind::Shift256
            | Kind::ShortMulLo
            | Kind::Uint256MulLo
    ) || calls.is_empty()
        || calls.len() > 1 << NumericAir::Kernel(Kernel(kind)).max_trace_log_height()
    {
        return Err("invalid packed fixed calls");
    }
    let multiply = matches!(kind, Kind::ShortMulLo | Kind::Uint256MulLo);
    let widths =
        if multiply { mul_lo::packed_widths(kind) } else { shift_div::packed_widths(kind)? };
    let mut output = PlaneWriter::new(widths, calls.len())?;
    let mut bytes = ByteCounts::default();
    for call in calls {
        if call.kind != kind {
            return Err("mixed packed fixed calls");
        }
        if multiply {
            mul_lo::fill(output.row()?, call, &mut bytes);
        } else {
            shift_div::fill(output.row()?, call, &mut bytes)?;
        }
    }
    Ok((output.finish(owner)?, bytes))
}

pub fn trace(kind: Kind, calls: &[Call]) -> Result<(HostTrace, ByteCounts), &'static str> {
    let width = width(kind).ok_or("unsupported RV64 fixed kernel")?;
    if calls.is_empty() || calls.iter().any(|c| c.kind != kind) {
        return Err("expected homogeneous RV64 fixed calls");
    }
    let height = calls.len().checked_next_power_of_two().ok_or("RV64 fixed height")?;
    if height > 1 << NumericAir::Kernel(Kernel(kind)).max_trace_log_height() {
        return Err("RV64 fixed capacity");
    }
    let mut main = vec![F::zero(); calls.len().checked_mul(width).ok_or("RV64 fixed trace size")?];
    let mut bytes = ByteCounts::default();
    for (row, call) in main.chunks_exact_mut(width).zip(calls) {
        match kind {
            Kind::EqIsZero256 | Kind::AddSubCmp256 => aligned::fill(row, call, &mut bytes),
            Kind::ShortMulLo | Kind::Uint256MulLo => super::mul_lo::fill(row, call, &mut bytes),
            Kind::Shift256 | Kind::ShortShift | Kind::Uint256DivRem | Kind::ProjectedDivRem => {
                super::shift_div::fill(row, call, &mut bytes)?
            }
            _ => unreachable!("fixed operation"),
        }
    }
    Ok((
        CompressedMatrix::new(RowMajorMatrix::new(main, width), PaddingRow::Zero { width }, height)
            .into(),
        bytes,
    ))
}

/// Read the same operand representation as the device writer, without
/// expanding a temporary list of effects for the host path.
pub fn aligned_trace(
    kind: Kind,
    calls: &[rv64::witness::AlignedRecord],
) -> Result<(HostTrace, ByteCounts), &'static str> {
    if calls.is_empty()
        || !matches!(kind, Kind::EqIsZero256 | Kind::AddSubCmp256)
        || calls.len() > 1 << NumericAir::Kernel(Kernel(kind)).max_trace_log_height()
    {
        return Err("invalid aligned RV64 call packet");
    }
    let width = aligned::width(kind);
    let mut main = vec![F::zero(); calls.len() * width];
    let mut counts = ByteCounts::default();
    for (row, call) in main.chunks_exact_mut(width).zip(calls) {
        if Kind::of_event_code(call.code) != Some(kind) {
            return Err("mixed aligned RV64 calls");
        }
        aligned::fill_record(row, kind, call, &mut counts);
    }
    let matrix = CompressedMatrix::new(
        RowMajorMatrix::new(main, width),
        PaddingRow::Zero { width },
        calls.len().next_power_of_two(),
    );
    Ok((matrix.into(), counts))
}

pub fn device_widths(kind: Kind) -> Result<Vec<u8>, &'static str> {
    match kind {
        Kind::Uint256MulLo | Kind::ShortMulLo => Ok(mul_lo::packed_widths(kind)),
        _ => shift_div::packed_widths(kind),
    }
}

impl Call {
    pub fn device_record<const N: usize>(
        &self,
        kind: Kind,
    ) -> Result<rv64::witness::FixedInput<N>, &'static str> {
        if self.kind != kind {
            return Err("mixed fixed device calls");
        }
        let mut cells = [0u64; N];
        let mode = if matches!(kind, Kind::ShortMulLo | Kind::Uint256MulLo) {
            if N != 10 {
                return Err("invalid multiply record size");
            }
            for e in &self.effects {
                *cells.get_mut(usize::from(e.site)).ok_or("multiply cell index")? = e.before;
            }
            0
        } else {
            if self.words.len() != N * 2 {
                return Err("invalid arithmetic snapshot size");
            }
            for (v, pair) in cells.iter_mut().zip(self.words.chunks_exact(2)) {
                *v = u64::from(pair[0]) | (u64::from(pair[1]) << 32);
            }
            if kind == Kind::ProjectedDivRem {
                u32::from(self.immediate)
            } else {
                self.code as u32
            }
        };
        Ok(rv64::witness::FixedInput { dst: self.dst, src: self.src, step: self.step, mode, cells })
    }
}

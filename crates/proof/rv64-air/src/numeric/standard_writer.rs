/// Canonical inputs and ordered RAM effects for one RV64 numerical operation.
pub struct Call {
    kind: Kind,
    code: SyscallCode,
    step: u32,
    pointers: [u64; 4],
    words: Vec<u32>,
    effects: Vec<CellEffect>,
}

impl Call {
    /// Read both input snapshots before applying the ordered writeback. Four-byte
    /// aligned pointers may cross cell and limb boundaries and may alias.
    pub fn from_execution(
        step: u32,
        code: SyscallCode,
        immediate: u16,
        dst: u64,
        src: u64,
        extra: Option<[u64; 2]>,
        result: &[u32],
        mut read_cell: impl FnMut(u64) -> u64,
    ) -> Result<Self, &'static str> {
        let kind = Kind::of_event_code(code as u32).ok_or("not a numerical call")?;
        if !kind.uses_standard_layout()
            || immediate != 0
            || (kind == Kind::U256) != extra.is_some()
            || (kind.single_argument() && src != 0)
        {
            return Err("invalid RV64 standard numerical call arguments");
        }
        let [lo, hi] = extra.unwrap_or_default();
        let pointers = [dst, src, lo, hi];
        let mut lengths = [0; 4];
        for segment in &kind.layout().segments {
            lengths[segment.pointer] = segment.word_count;
        }
        let mut memory = BTreeMap::new();
        for (&p, &len) in pointers.iter().zip(&lengths).filter(|(_, n)| **n != 0) {
            if p % 4 != 0 {
                return Err("misaligned RV64 numerical word pointer");
            }
            span::check_span(p, 4 * len)?;
        }
        let expected = if kind == Kind::U256 { lengths[2] + lengths[3] } else { lengths[0] };
        if result.len() != expected {
            return Err("invalid RV64 numerical result length");
        }
        let mut words = Vec::with_capacity(lengths[0] + lengths[1] + expected);
        for pointer in 0..2 {
            for i in 0..lengths[pointer] {
                let addr = pointers[pointer] + 4 * i as u64;
                let cell = *memory.entry(addr & !7).or_insert_with(|| read_cell(addr & !7));
                words.push((cell >> ((addr & 4) * 8)) as u32);
            }
        }
        words.extend_from_slice(result);
        let ranges = &kind.layout().segments;
        let event_count = ranges.iter().map(|s| s.cell_count(pointers[s.pointer] & 4 != 0)).sum();
        let mut effects = Vec::with_capacity(event_count);
        for s in ranges {
            let base = pointers[s.pointer];
            let split = usize::from(base & 4 != 0);
            let count = s.cell_count(split != 0);
            for i in 0..count {
                let address = (base & !7) + 8 * i as u64;
                let begin = (2 * i).saturating_sub(split);
                let end = (2 * i + 2 - split).min(s.word_count);
                let op = s.cell_operation(i, split != 0);
                let before = if op == WriteKind::FullOverwrite {
                    0
                } else {
                    *memory.entry(address).or_insert_with(|| read_cell(address))
                };
                let mut after = before;
                if s.write_kind != WriteKind::Read {
                    for word in begin..end {
                        let result_index = if s.pointer == 3 { lengths[2] + word } else { word };
                        let shift = 32 * ((word + split) % 2);
                        after = (after & !(u64::from(u32::MAX) << shift))
                            | (u64::from(result[result_index]) << shift);
                    }
                    memory.insert(address, after);
                }
                effects.push(CellEffect {
                    address,
                    step,
                    site: (s.first_site + i) as u16,
                    write_kind: op,
                    before,
                    after,
                });
            }
        }
        Ok(Self { kind, code, step, pointers, words, effects })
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

pub fn trace(kind: Kind, calls: &[Call]) -> Result<(HostTrace, ByteCounts), &'static str> {
    if !kind.uses_standard_layout() || calls.is_empty() || calls.iter().any(|c| c.kind != kind) {
        return Err("expected homogeneous standard numerical calls");
    }
    let height = calls.len().checked_next_power_of_two().ok_or("numeric trace height")?;
    if height > 1 << NumericAir::Kernel(Kernel(kind)).max_trace_log_height() {
        return Err("RV64 numerical packet capacity");
    }
    let width = width(kind);
    let mut bytes = ByteCounts::default();
    let mut main = vec![F::zero(); calls.len().checked_mul(width).ok_or("numeric trace size")?];
    crate::bytes::try_fill_rows(
        &mut bytes,
        &mut main,
        calls,
        width * 128,
        128,
        |bytes, (_, (group, batch))| -> Result<(), &'static str> {
            for (row, call) in group.chunks_exact_mut(width).zip(batch) {
                let (raw, extra) = row.split_at_mut(kind.raw_width());
                kind.populate(raw, call.code, &call.words, bytes)?;
                let [_, lo, hi] = CALL_METADATA;
                [raw[lo], raw[hi]] = limbs(call.step.into());
                let (pointers, cells) =
                    extra.split_at_mut(pointer_count(kind) * size_of::<Pointer<u8>>());
                for (row, &base) in
                    pointers.chunks_exact_mut(size_of::<Pointer<u8>>()).zip(&call.pointers)
                {
                    let p: &mut Pointer<_> = row.borrow_mut();
                    p.limbs = limbs(base);
                    p.high_half = F::from_bool(base & 4 != 0);
                }
                let mut cells = cells;
                let mut events = &call.effects[..];
                for s in &kind.layout().segments {
                    let base = call.pointers[s.pointer];
                    let split = base & 4 != 0;
                    let n = s.cell_count(split);
                    let (part, rest) = events.split_at(n);
                    events = rest;
                    let (local, next) = cells.split_at_mut(s.width());
                    cells = next;
                    let (carries, edge) = local.split_at_mut(s.word_count);
                    for (j, cs) in carries.chunks_exact_mut(2).enumerate() {
                        let c0 = ((base & !7) & 65535) + 8 * (j as u64 + 1) >= 65536;
                        let c1 = ((base >> 16) & 65535) + u64::from(c0) >= 65536;
                        cs.copy_from_slice(&[F::from_bool(c0), F::from_bool(c1)]);
                    }
                    if split {
                        let first: [F; 4] = limbs(part[0].before);
                        let last: [F; 4] = limbs(part[n - 1].before);
                        if s.write_kind == WriteKind::FullOverwrite {
                            edge[..4].copy_from_slice(&first);
                            edge[4..].copy_from_slice(&last);
                        } else {
                            edge[..2].copy_from_slice(&first[..2]);
                            edge[2..].copy_from_slice(&last[2..]);
                        }
                    }
                    if kind.check_ram_before_bytes() && s.write_kind != WriteKind::FullOverwrite {
                        for j in 0..s.word_count {
                            let index = j + usize::from(split);
                            let value = (part[index / 2].before >> (32 * (index % 2))) as u32;
                            bytes.add_u8_range_checks(&value.to_le_bytes());
                        }
                    }
                }
                assert!(events.is_empty() && cells.is_empty());
            }
            Ok(())
        },
    )?;
    let mut padding = numerical_air!(kind, air => air.padding_row::<F>());
    padding.resize(width, F::zero());
    Ok((
        CompressedMatrix::new(
            RowMajorMatrix::new(main, width),
            PaddingRow::General(padding),
            height,
        )
        .into(),
        bytes,
    ))
}

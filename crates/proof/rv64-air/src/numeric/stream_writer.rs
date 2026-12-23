impl Side<F> {
    fn fill_address(&mut self, address: u64, bytes: &mut ByteCounts) -> usize {
        self.address.fill(address & !7, bytes);
        let offset = (address % 8) as usize;
        self.alignment[offset] = F::one();
        offset
    }

    fn fill_cell(&mut self, cell: usize, value: u64, bytes: &mut ByteCounts) {
        let raw = value.to_le_bytes();
        self.present[cell] = F::one();
        self.before[cell] = raw.map(F::from_canonical_u8);
        for pair in raw.chunks_exact(2) {
            bytes.add_u8_range_check(pair[0], pair[1]);
        }
    }

    fn byte_at(&self, index: usize) -> F {
        self.before[index / 8][index % 8]
    }
}
pub(super) fn call(
    kind: Kind,
    step: u32,
    dst: u64,
    src: u64,
    len: usize,
    read: &mut impl FnMut(u64) -> u64,
) -> Result<CopyCall, &'static str> {
    let reverse = kind != Kind::MemcpyStream;
    check_span(src, len)?;
    check_span(dst, if reverse { 32 } else { len })?;
    if kind == Kind::ShortReverse && !dst.is_multiple_of(32) {
        return Err("RV64 short reverse destination alignment");
    }
    let mut sources = Vec::new();
    let mut writes: Vec<CellEffect> = Vec::new();
    for index in 0..len.div_ceil(BYTES) {
        let n = BYTES.min(len - index * BYTES);
        let destination_len = if reverse { 32 } else { n };
        let p = src + (index * BYTES) as u64;
        let d = dst + (index * BYTES) as u64;
        let mut values = [0u8; CELLS * 8];
        for (i, address) in ((p & !7)..p + n as u64).step_by(8).enumerate() {
            let v = read(address);
            values[i * 8..i * 8 + 8].copy_from_slice(&v.to_le_bytes());
            sources.push(CellEffect {
                step,
                site: (CELLS * index + i) as u16,
                address,
                write_kind: WriteKind::Read,
                before: v,
                after: v,
            });
        }
        let data = &values[(p % 8) as usize..(p % 8) as usize + n];
        for (i, address) in ((d & !7)..d + destination_len as u64).step_by(8).enumerate() {
            let full = address >= d && address + 8 <= d + destination_len as u64;
            // Only consecutive chunks can share a partially written cell.
            let before = if full {
                0
            } else if let Some(last) = writes.last().filter(|last| last.address == address) {
                last.after
            } else {
                read(address)
            };
            let mut output = before.to_le_bytes();
            for (lane, byte) in output.iter_mut().enumerate() {
                let p = address + lane as u64;
                if let Some(k) = p.checked_sub(d).filter(|k| *k < destination_len as u64) {
                    let k = k as usize;
                    *byte = if !reverse {
                        data[k]
                    } else if k < n {
                        data[n - 1 - k]
                    } else {
                        0
                    };
                }
            }
            let base = if reverse { REVERSE_WRITE_SITE } else { MEMORY_STREAM_WRITE_SITE };
            writes.push(CellEffect {
                step,
                site: (base + CELLS * index + i) as u16,
                address,
                write_kind: if full { WriteKind::FullOverwrite } else { WriteKind::SubWrite },
                before,
                after: u64::from_le_bytes(output),
            });
        }
    }
    sources.extend(writes);
    Ok(CopyCall { kind, step, dst, src, len, effects: sources })
}
pub(super) fn fill(main: &mut [F], call: &CopyCall, bytes: &mut ByteCounts) {
    let step = limbs(u64::from(call.step));
    for (index, row) in main.chunks_exact_mut(STREAM_WIDTH).enumerate() {
        let left = call.len - index * BYTES;
        let n = left.min(BYTES);
        let d = call.dst + (index * BYTES) as u64;
        let p = call.src + (index * BYTES) as u64;
        let row: &mut StreamRow<F> = row.borrow_mut();
        let sa = row.body.src.fill_address(p, bytes);
        let da = row.body.dst.fill_address(d, bytes);
        row.index = F::from_canonical_usize(index);
        row.first = F::from_bool(index == 0);
        row.more = F::from_bool(left > BYTES);
        let rest = left - n;
        row.rest = F::from_canonical_usize(rest);
        bytes.add_u8_range_check(rest as u8, 0);
        if index == 0 {
            bytes.add_u8_range_check((left - 1) as u8, 0);
        }
        let at = |i, src, dst, length| {
            state(
                step,
                F::from_canonical_usize(i),
                limbs(src),
                limbs(dst),
                F::from_canonical_usize(sa),
                F::from_canonical_usize(da),
                F::from_canonical_usize(length),
            )
        };
        if index > 0 {
            row.incoming = at(index, p & !7, d & !7, left);
        }
        if rest > 0 {
            row.outgoing = at(index + 1, (p & !7) + 32, (d & !7) + 32, rest);
        }
        let r = &mut row.body;
        r.active = F::one();
        r.step = step;
        r.live[..n].fill(F::one());
        let wb = MEMORY_STREAM_WRITE_SITE;
        for e in &call.effects {
            let site = usize::from(e.site);
            let (write, local) = if site < wb { (false, site) } else { (true, site - wb) };
            if local / CELLS != index {
                continue;
            }
            let cell = local % CELLS;
            if write {
                r.full[cell] = F::from_bool(e.write_kind == WriteKind::FullOverwrite);
                r.after[cell] = limbs(e.after);
                r.dst.fill_cell(cell, e.before, bytes);
            } else {
                r.src.fill_cell(cell, e.before, bytes);
            }
        }
        for k in 0..BYTES {
            r.payload[k] = r.src.byte_at(sa + k);
            if k < n {
                r.delta[k] = r.payload[k] - r.dst.byte_at(da + k);
            }
        }
    }
}

/// Project a single row independently of the batch writer.
pub fn stream_record(c: &CopyCall, index: usize) -> Result<rv64::witness::CopyChunk, &'static str> {
    if c.kind != Kind::MemcpyStream || index >= c.row_count() {
        return Err("invalid RV64 stream record index");
    }
    let offset = index * BYTES;
    let mut record = rv64::witness::CopyChunk {
        src: c.src + offset as u64,
        dst: c.dst + offset as u64,
        step: c.step,
        left: (c.len - offset) as u16,
        index: index as u16,
        ..Default::default()
    };
    for e in &c.effects {
        let site = usize::from(e.site);
        let write = site >= MEMORY_STREAM_WRITE_SITE;
        let local = if write { site - MEMORY_STREAM_WRITE_SITE } else { site };
        if local / CELLS >= c.row_count() {
            return Err("RV64 memcpy site outside call");
        }
        if local / CELLS != index {
            continue;
        }
        let cell = local % CELLS;
        if write {
            record.before[cell] = e.before;
            record.after[cell] = e.after;
        } else {
            record.source[cell] = e.before;
        }
    }
    Ok(record)
}

/// Fill exactly the rows needed by the calls in iteration order.
pub fn fill_stream_records<'a>(
    calls: impl Iterator<Item = &'a CopyCall>,
    mut out: &mut [rv64::witness::CopyChunk],
) -> Result<(), &'static str> {
    for c in calls {
        if c.kind != Kind::MemcpyStream || c.row_count() > out.len() {
            return Err("unexpected RV64 memcpy shape");
        }
        let (rows, rest) = out.split_at_mut(c.row_count());
        out = rest;
        for (index, row) in rows.iter_mut().enumerate() {
            let offset = index * BYTES;
            *row = rv64::witness::CopyChunk {
                src: c.src + offset as u64,
                dst: c.dst + offset as u64,
                step: c.step,
                left: (c.len - offset) as u16,
                index: index as u16,
                ..Default::default()
            };
        }
        // Read and write sites use separate ranges with the same stride.
        for e in &c.effects {
            let site = usize::from(e.site);
            let write = site >= MEMORY_STREAM_WRITE_SITE;
            let local = if write { site - MEMORY_STREAM_WRITE_SITE } else { site };
            let row = rows.get_mut(local / CELLS).ok_or("RV64 memcpy site outside call")?;
            let cell = local % CELLS;
            if write {
                row.before[cell] = e.before;
                row.after[cell] = e.after;
            } else {
                row.source[cell] = e.before;
            }
        }
    }
    if !out.is_empty() {
        return Err("short memcpy packet");
    }
    Ok(())
}

/// Allocate and fill a contiguous upload buffer for these calls.
pub fn stream_records(calls: &[CopyCall]) -> Result<Vec<rv64::witness::CopyChunk>, &'static str> {
    let rows = calls.iter().map(|c| c.row_count()).sum();
    let mut chunks = vec![Default::default(); rows];
    fill_stream_records(calls.iter(), &mut chunks)?;
    Ok(chunks)
}

#[cfg(test)]
#[test]
fn stream_upload_matches_individual_rows() {
    for len in 1..=256 {
        for src in 256..264 {
            for dst in 1024..1032 {
                let c = call(Kind::MemcpyStream, 23, dst, src, len, &mut |p| {
                    p.wrapping_mul(0x123456789abcdef)
                })
                .unwrap();
                let mut rows = stream_records(std::slice::from_ref(&c)).unwrap();
                for (i, row) in rows.iter().enumerate() {
                    let expected = stream_record(&c, i).unwrap();
                    assert_eq!(
                        (row.step, row.index, row.left, row.src, row.dst),
                        (expected.step, expected.index, expected.left, expected.src, expected.dst)
                    );
                    assert_eq!(
                        (row.source, row.before, row.after),
                        (expected.source, expected.before, expected.after)
                    );
                }
                rows.pop();
                assert!(fill_stream_records(std::iter::once(&c), &mut rows).is_err());
            }
        }
    }
}

pub fn reverse_record(c: &CopyCall) -> Result<rv64::witness::CopyChunk, &'static str> {
    if !matches!(c.kind, Kind::ReverseCopy32 | Kind::ShortReverse) || !(1..=32).contains(&c.len) {
        return Err("invalid reverse span");
    }
    let mut row = rv64::witness::CopyChunk {
        src: c.src,
        dst: c.dst,
        step: c.step,
        left: c.len as u16,
        ..Default::default()
    };
    for e in &c.effects {
        let i = usize::from(e.site);
        if i < REVERSE_WRITE_SITE {
            *row.source.get_mut(i).ok_or("reverse source site")? = e.before;
        } else {
            let j = i - REVERSE_WRITE_SITE;
            *row.before.get_mut(j).ok_or("reverse destination site")? = e.before;
            row.after[j] = e.after;
        }
    }
    Ok(row)
}

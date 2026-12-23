//! Borrowed ECALL input streams. Site order is the order authenticated by RAM.
use super::{Calls, Header, SyscallCode};
use abi::{
    blake2f::{MSG_WORDS, STATE_WORDS},
    memory_precompile::MEMORY_STREAM_WRITE_SITE,
    syscalls::{Aligned256, DivRemProjection, Shift256},
};
use rv64::{
    native_record::WriteKind::{self, *},
    witness::MemoryEffect as Effect,
};

type Result<T = ()> = std::result::Result<T, &'static str>;

#[derive(Default)]
pub struct Cursor {
    output: usize,
    recovery: usize,
    extra: usize,
    import: usize,
    oracle: usize,
    pushes: usize,
    cells: usize,
}

fn take<'a, T>(input: &mut &'a [T], n: usize) -> Result<&'a [T]> {
    let (first, tail) = input.split_at_checked(n).ok_or("short RV64 event stream")?;
    *input = tail;
    Ok(first)
}

/// The original operands followed by the final state, in RV64 cell order.
pub struct Blake2fCapture<'a> {
    pub state: &'a [u64; STATE_WORDS],
    pub message: &'a [u64; MSG_WORDS],
    pub result: &'a [u64; STATE_WORDS],
}

impl<'a> Blake2fCapture<'a> {
    pub fn decode(mut cells: &'a [u64]) -> Result<Self> {
        let state = take(&mut cells, STATE_WORDS)?.try_into().unwrap();
        let message = take(&mut cells, MSG_WORDS)?.try_into().unwrap();
        let result = cells.try_into().map_err(|_| "invalid BLAKE2F result length")?;
        Ok(Self { state, message, result })
    }
}

fn cell_count(address: u64, len: usize) -> usize {
    if len == 0 {
        0
    } else {
        ((address as usize & 7) + len).div_ceil(8)
    }
}

fn limbs(words: &[u64]) -> [u32; 8] {
    std::array::from_fn(|i| (words[i / 2] >> (32 * (i % 2))) as u32)
}

fn pack(words: &[u32]) -> [u64; 4] {
    std::array::from_fn(|i| u64::from(words[2 * i]) | u64::from(words[2 * i + 1]) << 32)
}

struct Sites<F> {
    step: u32,
    emit: F,
}

impl<F: FnMut(Effect) -> Result> Sites<F> {
    #[inline]
    fn cell(
        &mut self,
        address: u64,
        site: usize,
        kind: WriteKind,
        before: u64,
        after: u64,
    ) -> Result {
        (self.emit)(Effect::new(
            address,
            before,
            after,
            self.step,
            site.try_into().map_err(|_| "RAM site overflow")?,
            kind,
        )?)
    }

    #[inline]
    fn read(&mut self, base: u64, site: usize, words: &[u64]) -> Result {
        for (i, &v) in words.iter().enumerate() {
            self.cell((base & !7) + 8 * i as u64, site + i, Read, v, v)?;
        }
        Ok(())
    }

    #[inline]
    fn slot(
        &mut self,
        base: u64,
        site: usize,
        kind: WriteKind,
        before: &[u64],
        after: &[u64; 4],
    ) -> Result {
        for i in 0..4 {
            self.cell(base + 8 * i as u64, site + i, kind, before[i], after[i])?;
        }
        Ok(())
    }

    /// Emit a byte span, opening each original cell once. Only a split boundary
    /// can recur in a later site, so a single previous result is sufficient.
    fn span(
        &mut self,
        base: u64,
        bytes: &[u8],
        saved: &mut &[u64],
        first: usize,
        chunk: usize,
        stride: usize,
    ) -> Result {
        let mut last = None;
        for (part, data) in bytes.chunks(chunk).enumerate() {
            let mut n = 0;
            let mut site = first + part * stride;
            while n < data.len() {
                let addr = base + (part * chunk + n) as u64;
                let cell = addr & !7;
                let lo = (addr & 7) as usize;
                let count = (8 - lo).min(data.len() - n);
                let (kind, before) = if count == 8 {
                    (FullOverwrite, 0)
                } else if let Some((_, value)) = last.filter(|&(p, _)| p == cell) {
                    (SubWrite, value)
                } else {
                    (SubWrite, take(saved, 1)?[0])
                };
                let mut word = before.to_le_bytes();
                word[lo..lo + count].copy_from_slice(&data[n..n + count]);
                let after = u64::from_le_bytes(word);
                self.cell(cell, site, kind, before, after)?;
                last = Some((cell, after));
                site += 1;
                n += count;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        rv64::{Memory, Services},
        ExecutionConfig, RunError,
    };
    use rv64::execution::RunRequest;
    use std::collections::BTreeMap;
    #[derive(Default, Clone)]
    struct Mem(BTreeMap<u64, u64>);
    impl Memory for Mem {
        fn read(&mut self, a: u64) -> std::result::Result<u64, RunError> {
            Ok(*self.0.get(&a).unwrap_or(&0))
        }
        fn write(&mut self, a: u64, v: u64) -> std::result::Result<(), RunError> {
            self.0.insert(a, v);
            Ok(())
        }
        fn import(&mut self, _: u64, _: &[u8]) -> std::result::Result<(), RunError> {
            unreachable!()
        }
    }

    fn check(mem: Mem, calls: &[(SyscallCode, u16, u64, u64)]) -> Vec<Effect> {
        let mut guest = Services::new(RunRequest::default(), ExecutionConfig::default());
        let mut ram = mem.clone();
        let mut events = Calls::default();
        for (i, &(code, imm, a, b)) in calls.iter().enumerate() {
            let mut r = [0u64; 32];
            r[5] = code as u64 | (u64::from(imm) << 16);
            r[10] = a;
            r[11] = b;
            guest.execute(i as u32 + 1, &mut r, &mut ram, &mut events).unwrap();
        }
        let mut cpu = mem;
        let mut cur = Cursor::default();
        let mut effects = Vec::new();
        for h in &events.headers {
            cur.visit(&events, h, |e| {
                let prev = cpu.read(e.address).unwrap();
                if e.kind == FullOverwrite as u16 {
                    assert_eq!(e.before, 0);
                } else {
                    assert_eq!(e.before, prev, "{e:?}");
                }
                if e.kind == Read as u16 {
                    assert_eq!(e.after, prev);
                } else {
                    cpu.write(e.address, e.after).unwrap();
                }
                effects.push(e);
                Ok(())
            })
            .unwrap();
        }
        cur.finish(&events).unwrap();
        assert_eq!(cpu.0, ram.0);
        effects
    }

    #[test]
    fn copy_crosses_cells_and_sites() {
        for align in 0..8 {
            for len in 1..=256 {
                let mut mem = Mem::default();
                for i in 0..38 {
                    mem.0.insert(32 + 8 * i, 0x0102030405060708u64.wrapping_mul(i + 1));
                }
                let effects =
                    check(mem, &[(SyscallCode::MEMCPY_STREAM_IMM, len - 1, 40 + align, 39)]);
                let n = (len as usize).div_ceil(32);
                assert!(
                    effects.last().unwrap().site as usize >= MEMORY_STREAM_WRITE_SITE + 5 * (n - 1)
                );
            }
        }
    }

    #[test]
    fn full_width_calls_and_sponge_continuation() {
        use SyscallCode::*;
        let base = (1u64 << 40) + 32;
        for offset in [0, 4] {
            let mut mem = Mem::default();
            for i in 0..120 {
                mem.0.insert(base + 8 * i, 0x4321_8765_abc0_0000 + i);
            }
            check(
                mem,
                &[
                    (SHA_EXTEND, 0, base + offset, 0),
                    (SHA_COMPRESS, 0, base + offset, base + offset + 256),
                    (KECCAK256_INIT, 0, base + offset + 512, base + offset),
                    (KECCAK256_FINAL, 13, base + offset + 512, base + offset + 504),
                    (KECCAK_PERMUTE, 0, base + offset, 0),
                    (UINT256_SHR_IMM, 0, base, 1 << 32),
                    (UINT256_SWAP, 0, base, base + 32),
                    (UINT256_MUL_LO, 0, base + offset, base + 64 + offset),
                    (MEMSET_ZERO, 0, base + offset + 128, 120),
                ],
            );
        }
    }

    #[test]
    fn aliasing_bitmap() {
        let mut mem = Mem::default();
        mem.0.insert(32, 68);
        mem.0.insert(40, 64);
        mem.0.insert(64, 0x5b00_6100);
        mem.0.insert(96, 0x5b);
        let effects = check(mem, &[(SyscallCode::JUMPDEST_SCAN, 0, 64, 32)]);
        assert_eq!(effects[10].site, 11);
        assert_eq!(effects[11].site, 10);
    }
}

fn copy_bytes(addr: u64, words: &[u64], data: &mut [u8]) {
    let mut offset = (addr & 7) as usize;
    let mut n = 0;
    for &word in words {
        let len = (data.len() - n).min(8 - offset);
        data[n..n + len].copy_from_slice(&word.to_le_bytes()[offset..offset + len]);
        n += len;
        offset = 0;
    }
}

impl Cursor {
    pub fn finish(self, calls: &Calls) -> Result {
        if self.cells != calls.cells.len()
            || self.import != calls.imports.len()
            || self.output != calls.outputs.len()
            || self.recovery != calls.recoveries.len()
            || self.extra != calls.extra.len()
            || self.oracle != calls.oracle_ends.len()
            || self.pushes != calls.pushed_lengths.len()
        {
            return Err("unused RV64 event input");
        }
        Ok(())
    }

    fn outputs<'a>(&mut self, calls: &'a Calls, len: usize) -> Result<&'a [u32]> {
        let data = calls
            .outputs
            .get(self.output..self.output + len)
            .ok_or("short arithmetic result stream")?;
        self.output += len;
        Ok(data)
    }

    pub fn visit(
        &mut self,
        calls: &Calls,
        h: &Header,
        emit: impl FnMut(Effect) -> Result,
    ) -> Result {
        use SyscallCode::*;
        let (code, immediate) =
            SyscallCode::decode(h.selector.into()).ok_or("unknown captured syscall")?;
        let [dst, src] = h.args;
        let mut data = calls.cells.get(self.cells..h.end).ok_or("invalid cell stream bounds")?;
        self.cells = h.end;
        let mut sites = Sites { step: h.step, emit };
        if let Some(op) = Aligned256::from_code(code as u32) {
            let x = take(&mut data, 4)?;
            let y = if op == Aligned256::IsZero { &[0u64; 4][..] } else { take(&mut data, 4)? };
            if op == Aligned256::Swap {
                sites.slot(src, 0, SubWrite, y, x.try_into().unwrap())?;
                sites.slot(dst, 8, SubWrite, x, y.try_into().unwrap())?;
            } else {
                let unary = op == Aligned256::IsZero;
                if !unary {
                    sites.read(src, 0, y)?;
                }
                sites.slot(
                    dst,
                    if unary { 0 } else { 4 },
                    SubWrite,
                    x,
                    &pack(&op.destination(&limbs(x), &limbs(y))),
                )?;
            }
        } else if let Some(op) = Shift256::from_code(code as u32) {
            let x = take(&mut data, 4)?;
            let amount = if op.scalar() {
                Shift256::scalar_amount(src)
            } else {
                let y = take(&mut data, 4)?;
                sites.read(src, 0, y)?;
                op.amount(0, &limbs(y))
            };
            sites.slot(dst, 4, SubWrite, x, &pack(&op.destination(&limbs(x), amount)))?;
        } else {
            match code {
                HALT | COMMIT | HINT_LEN => {}
                PUBLIC_WRITE | DEBUG_WRITE | HINT_ORACLE => {
                    let (at, len) = if code == HINT_ORACLE {
                        let end =
                            *calls.oracle_ends.get(self.oracle).ok_or("missing oracle boundary")?;
                        if !(self.pushes..=calls.pushed_lengths.len()).contains(&end) {
                            return Err("invalid oracle reply range");
                        }
                        self.oracle += 1;
                        self.pushes = end;
                        let (_, len) = abi::OracleId::unpack_arg0(
                            dst.try_into().map_err(|_| "oracle argument")?,
                        )
                        .ok_or("oracle id")?;
                        (src, usize::from(len))
                    } else {
                        (dst, src as usize)
                    };
                    take(&mut data, cell_count(at, len))?;
                }
                HINT_READ => {
                    let frame = calls.imports.get(self.import).ok_or("missing import")?;
                    self.import += 1;
                    if frame.len() as u64 != src {
                        return Err("invalid import length");
                    }
                    for (index, bytes) in frame.chunks(8).enumerate() {
                        let mut word = [0; 8];
                        word[..bytes.len()].copy_from_slice(bytes);
                        (sites.emit)(Effect::hint(
                            dst + 8 * index as u64,
                            h.step,
                            u64::from_le_bytes(word),
                        )?)?;
                    }
                }
                UINT256_DIVREM | UINT256_ADDMOD => {
                    let x = take(&mut data, 4)?;
                    sites.read(src, 0, take(&mut data, 4)?)?;
                    let result = self.outputs(calls, 16)?;
                    let (q, r) = (pack(result), pack(&result[8..]));
                    if code == UINT256_ADDMOD {
                        sites.read(src + 32, 4, take(&mut data, 4)?)?;
                        sites.slot(dst, 8, SubWrite, x, &r)?;
                    } else if let Some(p) = DivRemProjection::decode(immediate) {
                        sites.slot(dst, 4, SubWrite, x, if p.remainder { &r } else { &q })?;
                    } else {
                        sites.slot(dst, 4, SubWrite, x, &q)?;
                        sites.slot(dst + 32, 8, FullOverwrite, &[0; 4], &r)?;
                    }
                }
                STORE_U32_ZEXT256 => sites.slot(dst, 0, FullOverwrite, &[0; 4], &[src, 0, 0, 0])?,
                MEMCPY_STREAM_IMM | REVERSE_COPY32 | MEMSET_ZERO => {
                    let mut bytes = [0u8; 256];
                    let reverse = code == REVERSE_COPY32;
                    let len = if reverse {
                        32usize.checked_sub(immediate as usize).ok_or("invalid reverse length")?
                    } else if code == MEMSET_ZERO {
                        src as usize
                    } else {
                        immediate as usize + 1
                    };
                    if len == 0 || len > bytes.len() {
                        return Err("invalid stream length");
                    }
                    if code != MEMSET_ZERO {
                        let words = take(&mut data, cell_count(src, len))?;
                        copy_bytes(src, words, &mut bytes[..len]);
                        for (i, chunk) in bytes[..len].chunks(32).enumerate() {
                            sites.read(
                                src + 32 * i as u64,
                                5 * i,
                                &words[4 * i..4 * i + cell_count(src, chunk.len())],
                            )?;
                        }
                    }
                    if reverse {
                        bytes[..len].reverse();
                        sites.span(dst, &bytes[..32], &mut data, 9, 32, 5)?;
                    } else {
                        let chunk = if code == MEMSET_ZERO { 256 } else { 32 };
                        sites.span(
                            dst,
                            &bytes[..len],
                            &mut data,
                            MEMORY_STREAM_WRITE_SITE,
                            chunk,
                            5,
                        )?;
                    }
                }
                SECP256K1_RECOVER => {
                    let saved = calls.recoveries.get(self.recovery).ok_or("missing K1 recovery")?;
                    self.recovery += 1;
                    if saved.odd != (immediate != 0) {
                        return Err("K1 parity mismatch");
                    }
                    for (i, chunk) in saved.input.chunks_exact(8).enumerate() {
                        let v = u64::from_le_bytes(chunk.try_into().unwrap());
                        sites.cell(src + 8 * i as u64, i, Read, v, v)?;
                    }
                    sites.span(dst, &saved.result.output(), &mut data, 12, 68, 9)?;
                }
                BLAKE2B_ROUNDS => {
                    let capture = Blake2fCapture::decode(std::mem::take(&mut data))?;
                    for (i, (&before, &after)) in
                        capture.state.iter().zip(capture.result).enumerate()
                    {
                        sites.cell(dst + 8 * i as u64, i, SubWrite, before, after)?;
                    }
                    sites.read(dst + 8 * STATE_WORDS as u64, STATE_WORDS, capture.message)?;
                }
                KECCAK256_SHORT | KECCAK256_INIT | KECCAK256_MID | KECCAK256_FINAL => {
                    let more = super::sponge::has_more(code);
                    if super::sponge::needs_previous(code) {
                        let state = take(&mut data, 27)?;
                        if (state[0] >> (8 * (dst & 4))) as u32 as u64 != state[1]
                            || state[1] >= h.step as u64
                        {
                            return Err("invalid captured sponge predecessor");
                        }
                    }
                    let len = if more { 136 } else { immediate as usize };
                    sites.read(src, 0, take(&mut data, cell_count(src, len))?)?;
                    let output = take(&mut data, 25)?;
                    if more {
                        sites.span(dst, &h.step.to_le_bytes(), &mut data, 40, 4, 1)?;
                    } else {
                        let bytes: [[u8; 8]; 4] = std::array::from_fn(|i| output[i].to_le_bytes());
                        sites.span(dst, bytes.as_flattened(), &mut data, 40, 4, 1)?;
                    }
                }
                KECCAK_PERMUTE => {
                    let before = take(&mut data, cell_count(dst, 200))?;
                    let output = take(&mut data, 25)?;
                    let bytes: [[u8; 8]; 25] = std::array::from_fn(|i| output[i].to_le_bytes());
                    sites.update(dst, 0, before, bytes.as_flattened())?;
                    if dst & 4 != 0 {
                        take(&mut data, 2)?;
                    }
                }
                _ => self.other(calls, h, code, &mut data, &mut sites)?,
            }
        }
        if !data.is_empty() {
            return Err("trailing RV64 event cells");
        }
        Ok(())
    }
}

impl<F: FnMut(Effect) -> Result> Sites<F> {
    fn update(&mut self, dst: u64, site: usize, before: &[u64], bytes: &[u8]) -> Result {
        let mut cursor = 0;
        for (i, &word) in before.iter().enumerate() {
            let mut value = word.to_le_bytes();
            let lo = if i == 0 { (dst & 7) as usize } else { 0 };
            let n = (bytes.len() - cursor).min(8 - lo);
            value[lo..lo + n].copy_from_slice(&bytes[cursor..cursor + n]);
            self.cell(
                (dst & !7) + 8 * i as u64,
                site + i,
                SubWrite,
                word,
                u64::from_le_bytes(value),
            )?;
            cursor += n;
        }
        if cursor != bytes.len() {
            return Err("short update");
        }
        Ok(())
    }
}

impl Cursor {
    fn other<F: FnMut(Effect) -> Result>(
        &mut self,
        calls: &Calls,
        h: &Header,
        code: SyscallCode,
        data: &mut &[u64],
        sites: &mut Sites<F>,
    ) -> Result {
        use SyscallCode::*;
        let [a, b] = h.args;
        match code {
            JUMPDEST_SCAN => {
                let descriptor = take(data, 2)?;
                sites.read(b, 0, descriptor)?;
                let (dst, len) = (descriptor[0], descriptor[1] as usize);
                let code = take(data, cell_count(a, len))?;
                let mut skip = 0;
                let mut previous = 0;
                // Snapshot reads precede any bitmap updates, including when the spans overlap.
                for i in 0..len / 32 {
                    sites.read(a + 32 * i as u64, 2, &code[4 * i..4 * i + cell_count(a, 32)])?;
                }
                for i in 0..len / 32 {
                    let mut bytes = [0; 32];
                    copy_bytes(a, &code[4 * i..4 * i + cell_count(a, 32)], &mut bytes);
                    let words: [u32; 8] = std::array::from_fn(|j| {
                        u32::from_le_bytes(bytes[j * 4..j * 4 + 4].try_into().unwrap())
                    });
                    let mask = abi::memory_precompile::jumpdest_bitmap(&words, &mut skip);
                    let at = dst + 4 * i as u64;
                    if i == 0 || at & 4 == 0 {
                        previous = take(data, 1)?[0];
                    }
                    let next = rv64::semantics::store(rv64::Opcode::SW, at, mask.into(), previous);
                    sites.cell(at & !7, 10 + ((at & 4) / 4) as usize, SubWrite, previous, next)?;
                    previous = next;
                }
            }
            RLP_BRANCH_SCAN => {
                let descriptor = take(data, 2)?;
                sites.read(a, 0, descriptor)?;
                let (node, bounds) = (descriptor[0], descriptor[1]);
                let (begin, end) = (bounds as u32, (bounds >> 32) as u32);
                let wide = h.selector >> 16 == 1;
                let mut cache = None;
                let mut index = 0;
                let mut error = None;
                let offsets = if wide || end <= u16::MAX as u32 {
                    abi::rlp_branch::scan(begin, end, |offset| {
                        let at = node.saturating_add(u64::from(offset));
                        let base = at & !7;
                        if !matches!(cache,Some((addr,_)) if addr==base) {
                            let value = match take(data, 1) {
                                Ok(v) => v[0],
                                Err(e) => {
                                    error = Some(e);
                                    return 0;
                                }
                            };
                            if let Err(e) = sites.cell(base, 4 + index, Read, value, value) {
                                error = Some(e);
                                return 0;
                            }
                            cache = Some((base, value));
                        }
                        index += 1;
                        (cache.unwrap().1 >> (8 * (at & 7))) as u8
                    })
                } else {
                    None
                };
                if let Some(e) = error {
                    return Err(e);
                }
                if let Some(offsets) = offsets {
                    let unit = if wide { 4 } else { 2 };
                    let mut bytes = [0; 4 * abi::rlp_branch::OFFSETS];
                    for (dst, x) in bytes.chunks_exact_mut(unit).zip(offsets) {
                        dst.copy_from_slice(&x.to_le_bytes()[..unit]);
                    }
                    sites.span(b, &bytes[..unit * offsets.len()], data, 32, bytes.len(), 0)?;
                }
                sites.span(a + 16, &u32::from(offsets.is_some()).to_le_bytes(), data, 63, 4, 1)?;
            }
            SHA_EXTEND => {
                let mut cells = [0u64; 33];
                let initial = take(data, cell_count(a, 64))?;
                cells[..initial.len()].copy_from_slice(initial);
                let rest = take(data, cell_count(a + 64, 192))?;
                cells[8..8 + rest.len()].copy_from_slice(rest);
                let outputs = self.outputs(calls, 48)?;
                for (round, &word) in outputs.iter().enumerate() {
                    let at = a + 64 + round as u64 * 4;
                    for (site, delta) in [15, 2, 16, 7, 0].into_iter().enumerate() {
                        let ptr = at - 4 * delta;
                        if delta == 16 && ptr & 4 == 0 {
                            continue;
                        }
                        let cell = &mut cells[((ptr - (a & !7)) / 8) as usize];
                        let before = *cell;
                        if delta == 0 {
                            *cell =
                                rv64::semantics::store(rv64::Opcode::SW, ptr, word.into(), before);
                        }
                        sites.cell(
                            ptr & !7,
                            5 * round + site,
                            WriteKind::from_write(delta == 0),
                            before,
                            *cell,
                        )?;
                    }
                }
            }
            SHA_COMPRESS => {
                let schedule = take(data, cell_count(a, 256))?;
                for i in 0..64 {
                    let at = a + 4 * i as u64;
                    let v = schedule[((at - (a & !7)) / 8) as usize];
                    sites.cell(at & !7, i, Read, v, v)?;
                }
                let mut state = [0; 5];
                let n = cell_count(b, 32);
                state[..n].copy_from_slice(take(data, n)?);
                for (i, &word) in self.outputs(calls, 8)?.iter().enumerate() {
                    let at = b + 4 * i as u64;
                    let value = &mut state[((at - (b & !7)) / 8) as usize];
                    let before = *value;
                    *value = rv64::semantics::store(rv64::Opcode::SW, at, word.into(), before);
                    sites.cell(at & !7, 64 + i, SubWrite, before, *value)?;
                }
                if b & 4 != 0 {
                    take(data, 2)?;
                }
            }
            U256XU2048_MUL => {
                let &[low, high] =
                    calls.extra.get(self.extra).ok_or("missing U256 pointer pair")?;
                self.extra += 1;
                sites.read(a, 0, take(data, cell_count(a, 32))?)?;
                sites.read(b, 8, take(data, cell_count(b, 256))?)?;
                let words = self.outputs(calls, 72)?;
                let output: [[u8; 4]; 72] = std::array::from_fn(|i| words[i].to_le_bytes());
                sites.span(low, &output.as_flattened()[..256], data, 72, 256, 0)?;
                sites.span(high, &output.as_flattened()[256..], data, 136, 32, 0)?;
            }
            _ => {
                let (lhs, rhs) =
                    super::standard::layout(code).ok_or("unsupported numerical event")?;
                let x = take(data, cell_count(a, 4 * lhs))?;
                let y = take(data, cell_count(b, 4 * rhs))?;
                sites.read(b, 0, y)?;
                if code == UINT256_MUL_LO {
                    let mut xb = [0; 32];
                    let mut yb = [0; 32];
                    copy_bytes(a, x, &mut xb);
                    copy_bytes(b, y, &mut yb);
                    let low = ruint::aliases::U256::from_le_bytes(xb)
                        .wrapping_mul(ruint::aliases::U256::from_le_bytes(yb));
                    sites.update(a, 5, x, &low.to_le_bytes::<32>())?;
                } else {
                    let mut bytes = [0; 96];
                    let result = self.outputs(calls, lhs)?;
                    for (dst, word) in bytes.chunks_exact_mut(4).zip(result) {
                        dst.copy_from_slice(&word.to_le_bytes());
                    }
                    sites.update(a, rhs, x, &bytes[..4 * lhs])?;
                }
                if a & 4 != 0 {
                    take(data, 2)?;
                }
            }
        }
        Ok(())
    }
}

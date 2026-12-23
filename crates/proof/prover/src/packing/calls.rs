//! Tail packets and SHA controllers and rounds can borrow the same immutable call chunks.
use super::{hash_profile, numeric_profile, CallChunk, ChunkStorage, HostRows, Packet, Profile};
use prover_core::engine::{
    raw::BackendTrace,
    working_set::{Lease, Payload},
};
use rv64::witness::{AlignedRecord, CallRecords, CopyChunk, DeviceWitness, FixedInput};
use rv64_air::{
    hash::{self, sha256},
    numeric::{
        self, blake2f, fixed, jumpdest, keccak_controller, rlp, sponge, standard, Kind, SpongeLinks,
    },
    precompiles::k1_recover,
};
use std::{ops::Range, sync::Arc};

type Result<T> = std::result::Result<T, &'static str>;
pub(crate) mod flat;

// Keep the profile tag only until the event enters its homogeneous pool.
pub(crate) struct Inline<T>(pub Kind, pub T);
impl<T> Inline<T> {
    fn owned_bytes(&self) -> usize {
        0
    }
    fn record(self) -> T {
        self.1
    }
}

macro_rules! columns {
    ($( $variant:ident($ty:ty) => $stored:ty, $move:expr; )+) => {
        pub(crate) enum Call { $( $variant($ty), )+ }
        pub(super) enum Data { $( $variant(Vec<$stored>), )+ }
        impl Call {
            pub(crate) fn owned_bytes(&self) -> usize {
                match self { $(Self::$variant(v) => v.owned_bytes() + size_of::<$stored>().saturating_sub(size_of::<$ty>()),)+ }
            }
            pub(super) fn columns(&self) -> Columns {
                let data = match self { $(Self::$variant(_) => Data::$variant(Vec::new()),)+ };
                Columns { data, heap: 0 }
            }
        }
        impl Columns {
            // Some sources own a small allocation per call. Split only the
            // final owner's destructor work. Plain inline rows remain O(1).
            pub(super) fn release_nested(&mut self) {
                use rayon::prelude::*;
                match &mut self.data {
                    $( Data::$variant(v) if std::mem::needs_drop::<$stored>() && v.len() >= 4096 => {
                        std::mem::take(v).into_par_iter().with_min_len(512).for_each(drop);
                    }, )+
                    _ => {}
                }
            }

            pub(super) fn len(&self) -> usize {
                match &self.data { $(Data::$variant(v) => v.len(),)+ }
            }
            pub(super) fn append(&mut self, call: Call, charge: &mut Payload, extra: usize) -> Result<()> {
                match (&mut self.data,call) {
                    $((Data::$variant(v),Call::$variant(c)) => {
                        self.heap = self.heap.checked_add(c.owned_bytes()).ok_or("call storage overflow")?;
                        let cap = (v.len()+1).max(4).next_power_of_two();
                        charge.ensure(self.heap + cap*size_of::<$stored>() + extra)
                            .map_err(|_| "RV64 precompile pool storage")?;
                        v.push(($move)(c));
                    })+
                    _ => return Err("heterogeneous RV64 precompile packet"),
                }
                Ok(())
            }
        }
    }
}

// The aligned record is entirely inline. The vector capacity is charged in append.
pub(crate) struct Aligned(pub AlignedRecord);
impl Aligned {
    fn owned_bytes(&self) -> usize {
        0
    }
}

pub(crate) struct Blake2f(pub Box<blake2f::Call>);
impl Blake2f {
    fn owned_bytes(&self) -> usize {
        0 // The destination column owns inline calls and charges its capacity.
    }
}

columns! {
    Store(numeric::CapturedCopy<0>) => numeric::CapturedCopy<0>, std::convert::identity;
    Copy32(numeric::CapturedCopy<4>) => numeric::CapturedCopy<4>, std::convert::identity;
    Swap(numeric::CapturedCopy<8>) => numeric::CapturedCopy<8>, std::convert::identity;
    Aligned(Aligned) => AlignedRecord, |v: Aligned| v.0;
    Memory(numeric::CopyCall) => numeric::CopyCall, std::convert::identity;
    Reverse(Inline<CopyChunk>) => CopyChunk, Inline::record;
    Shift(Inline<FixedInput<8>>) => FixedInput<8>, Inline::record;
    Multiply(Inline<FixedInput<10>>) => FixedInput<10>, Inline::record;
    Division(Inline<FixedInput<20>>) => FixedInput<20>, Inline::record;
    Jump(jumpdest::Call) => jumpdest::Call, std::convert::identity;
    Arithmetic(standard::Call) => standard::Call, std::convert::identity;
    Sha(sha256::Call) => sha256::Call, std::convert::identity;
    K1(Box<k1_recover::Call>) => k1_recover::Call, |v:Box<k1_recover::Call>| *v;
    Rlp(Box<rlp::Call>) => rlp::Call, |v:Box<rlp::Call>| *v;
    Keccak(Box<keccak_controller::Call>) => keccak_controller::Call, |v:Box<keccak_controller::Call>| *v;
    Sponge(Box<sponge::Call>) => sponge::Call, |v:Box<sponge::Call>| *v;
    Blake2f(Blake2f) => blake2f::Call, |v: Blake2f| *v.0;
}

pub(super) struct Columns {
    data: Data,
    heap: usize,
}

impl Call {
    pub(super) fn profile(&self) -> Profile {
        let k = match self {
            Self::Store(_) => Kind::StoreU32Zext256,
            Self::Copy32(_) => Kind::Copy32,
            Self::Swap(_) => Kind::Swap256,
            Self::Aligned(r) => Kind::of_event_code(r.0.code).expect("validated aligned selector"),
            Self::Memory(e) => e.kind(),
            Self::Reverse(e) => e.0,
            Self::Shift(e) => e.0,
            Self::Multiply(e) => e.0,
            Self::Division(e) => e.0,
            Self::Arithmetic(e) => e.kind(),
            Self::Jump(_) => Kind::Jumpdest,
            Self::K1(_) => Kind::K1Recover,
            Self::Rlp(_) => Kind::RlpBranchScan,
            Self::Sponge(_) => Kind::KeccakSponge,
            Self::Blake2f(_) => Kind::Blake2f,
            Self::Sha(e) => {
                return match e.kind() {
                    hash::Kind::Keccak => Profile::Keccak,
                    hash::Kind::ShaExtend => Profile::ShaExtend,
                    hash::Kind::ShaCompress => Profile::ShaCompress,
                }
            }
            Self::Keccak(_) => return Profile::Keccak,
        };
        Profile::NUMERIC[k as usize]
    }
    pub(super) fn rows(&self) -> usize {
        match self {
            Self::Memory(e) => e.row_count(),
            Self::Jump(e) => e.row_count(),
            _ => 1,
        }
    }

    pub(super) fn blake2f_round_rows(&self) -> Option<usize> {
        match self {
            Self::Blake2f(call) => Some(call.0.round_rows()),
            _ => None,
        }
    }
}

pub(crate) fn device_profile(profile: Profile) -> bool {
    profile.is_alu()
        || matches!(profile, Profile::Keccak | Profile::KeccakRounds)
        || matches!(
            numeric_profile(profile),
            Some(
                Kind::EqIsZero256
                    | Kind::AddSubCmp256
                    | Kind::MemcpyStream
                    | Kind::KeccakSponge
                    | Kind::Swap256
                    | Kind::ReverseCopy32
                    | Kind::ShortReverse
                    | Kind::Uint256MulLo
                    | Kind::ShortMulLo
                    | Kind::Shift256
                    | Kind::ShortShift
                    | Kind::Uint256DivRem
                    | Kind::ProjectedDivRem
                    | Kind::Blake2f
            )
        )
}

impl Columns {
    pub(super) fn event_rows(&self, index: usize) -> usize {
        match &self.data {
            Data::Memory(v) => v[index].row_count(),
            Data::Jump(v) => v[index].row_count(),
            _ => 1,
        }
    }

    fn rows(
        &self,
        profile: Profile,
        span: Range<usize>,
        links: Option<&SpongeLinks>,
        packed: bool,
        owner: Option<&Arc<Lease>>,
        collect_bytes: bool,
    ) -> Result<HostRows> {
        if let Some(k) = hash_profile(profile) {
            let (matrix, counts) = match &self.data {
                Data::Sha(v) => sha256::trace_chunks(k, &[&v[span]], collect_bytes)?,
                Data::Keccak(v) => keccak_controller::trace_chunks(&[&v[span]], collect_bytes)?,
                _ => return Err("invalid RV64 hash source"),
            };
            return Ok((vec![(k.name(), matrix)], counts));
        }
        let k = numeric_profile(profile).ok_or("invalid RV64 numeric source")?;
        let (matrix, counts) = match &self.data {
            Data::Store(v) => numeric::captured_copy_trace(k, &v[span], packed, owner)?,
            Data::Copy32(v) => numeric::captured_copy_trace(k, &v[span], packed, owner)?,
            Data::Swap(v) => numeric::captured_copy_trace(k, &v[span], packed, owner)?,
            Data::Aligned(v) => fixed::aligned_trace(k, &v[span])?,
            Data::Reverse(v) => {
                let calls = v[span].iter().map(flat::reverse_host).collect::<Result<Vec<_>>>()?;
                if !packed {
                    numeric::trace(k, &calls)?
                } else if k == Kind::ShortReverse {
                    numeric::packed_short_trace(&calls, owner)?
                } else {
                    numeric::packed_copy_trace(k, &calls, owner)?
                }
            }
            Data::Memory(v) if k == Kind::MemsetZero => {
                numeric::zero_rows(&v[span], packed, owner)?
            }
            Data::Memory(v) => numeric::trace(k, &v[span])?,
            Data::Shift(v) => flat::host(k, v[span].iter().map(flat::shift_host), packed, owner)?,
            Data::Multiply(v) => {
                flat::host(k, v[span].iter().map(flat::multiply_host), packed, owner)?
            }
            Data::Division(v) => {
                flat::host(k, v[span].iter().map(|r| flat::division_host(k, r)), packed, owner)?
            }
            Data::Arithmetic(v) => standard::trace(k, &v[span])?,
            Data::Rlp(v) => rlp::trace_rows(&v[span], packed, owner)?,
            Data::Sponge(v) => sponge::trace(&v[span], links)?,
            Data::K1(v) => {
                let (traces, counts) = k1_recover::packed_rows(&v[span])?;
                return Ok((traces, Some(counts)));
            }
            Data::Blake2f(_) => return Err("BLAKE2F rows require both sources"),
            Data::Jump(v) => {
                let (m, counts, dictionary) = jumpdest::trace_rows(&v[span], packed, owner)?;
                let name = rv64_air::precompiles::direct::jumpdest::DICTIONARY;
                return Ok((vec![(k.source_name(), m), (name.into(), dictionary)], Some(counts)));
            }
            _ => return Err("invalid RV64 call data"),
        };
        Ok((vec![(k.source_name(), matrix)], Some(counts)))
    }
}

// Only hash calls and sponges feed multiple independently sealed chips.
// Borrow each active range; no call data are cloned when one chip fills.
fn slices<'a, T>(
    chunks: &'a [Arc<CallChunk>],
    range: Option<&Range<usize>>,
    read: impl Fn(&Data) -> Option<&[T]>,
) -> Result<Vec<&'a [T]>> {
    super::chunk_ranges(chunks, range)
        .map(|(chunk, span)| {
            let ChunkStorage::Native(columns) = chunk else {
                return Err("mixed RV64 call data");
            };
            Ok(&read(&columns.data).ok_or("RV64 call profile mismatch")?[span])
        })
        .collect()
}

pub(super) fn host(
    chunks: &[Arc<CallChunk>],
    range: Option<&Range<usize>>,
    profile: Profile,
    links: Option<&SpongeLinks>,
    packed: bool,
    owner: Option<&Arc<Lease>>,
    collect_bytes: bool,
) -> Result<HostRows> {
    if chunks.len() == 1 {
        let (storage, span) =
            super::chunk_ranges(chunks, range).next().ok_or("empty RV64 call packet")?;
        let ChunkStorage::Native(columns) = storage else {
            return Err("expected native call columns");
        };
        return columns.rows(profile, span, links, packed, owner, collect_bytes);
    }
    let (name, (trace, counts)) = if let Some(k) = hash_profile(profile) {
        if k.kind == hash::Kind::Keccak {
            let calls =
                slices(
                    chunks,
                    range,
                    |data| if let Data::Keccak(v) = data { Some(v) } else { None },
                )?;
            (k.name(), keccak_controller::trace_chunks(&calls, collect_bytes)?)
        } else {
            let calls =
                slices(chunks, range, |data| if let Data::Sha(v) = data { Some(v) } else { None })?;
            (k.name(), sha256::trace_chunks(k, &calls, collect_bytes)?)
        }
    } else if numeric_profile(profile) == Some(Kind::KeccakSponge) {
        let calls =
            slices(chunks, range, |data| if let Data::Sponge(v) = data { Some(v) } else { None })?;
        let (trace, counts) = sponge::trace_chunks(&calls, links)?;
        (Kind::KeccakSponge.source_name(), (trace, Some(counts)))
    } else {
        return Err("unexpected RV64 call chunk boundary");
    };
    Ok((vec![(name, trace)], counts))
}

fn blake2f_slices<'a>(
    chunks: &'a [Arc<CallChunk>],
    range: Option<&Range<usize>>,
) -> Result<Vec<&'a [blake2f::Call]>> {
    slices(chunks, range, |data| if let Data::Blake2f(calls) = data { Some(calls) } else { None })
}

impl Packet {
    pub(crate) fn blake2f_calls(&self) -> Result<Vec<&[blake2f::Call]>> {
        blake2f_slices(&self.chunks, self.event_range.as_ref())
    }
    pub(super) fn is_native(&self) -> bool {
        self.chunks.first().is_some_and(|c| matches!(&c.storage, ChunkStorage::Native(_)))
    }

    pub(crate) fn native_host(
        &self,
        packed: bool,
        owner: Option<&Arc<Lease>>,
        collect_bytes: bool,
    ) -> Result<HostRows> {
        if let Some((mut traces, counts)) = self.take_cpu_rows()? {
            for (_, trace) in &mut traces {
                if let prover_core::engine::raw::HostTrace::Packed(packed) = trace {
                    std::sync::Arc::get_mut(packed)
                        .ok_or("shared packed rows before publication")?
                        .lease = owner.cloned();
                }
            }
            return Ok((traces, counts));
        }
        host(
            &self.chunks,
            self.event_range.as_ref(),
            self.profile,
            self.sponge_links.as_ref().map(|l| &l.rows),
            packed,
            owner,
            collect_bytes,
        )
    }

    pub(crate) fn native_device<B: crate::backend::CoreBackend>(
        &self,
        backend: &B,
        counts: Option<&<B::Witness as DeviceWitness>::ByteCounts>,
    ) -> Result<Option<BackendTrace<B::Resident>>> {
        if !backend.uses_packed_originals()
            || !backend.uses_call_writer()
            || !device_profile(self.profile)
            || !self.is_native()
        {
            return Ok(None);
        }
        let chunks = &self.chunks;
        let range = self.event_range.as_ref();
        // As with the aligned writer, walk borrowed segments right into pinned
        // storage. A table spanning multiple pool chunks still has one upload.
        macro_rules! stream_fixed {
            ($data:ident, $variant:ident, $convert:expr, $widths:expr) => {{
                let parts =
                    slices(chunks, range, |d| if let Data::$data(v) = d { Some(v) } else { None })?;
                let n = parts.iter().map(|s| s.len()).sum();
                let mut rows = parts.iter().flat_map(|s| s.iter());
                let mut next = || rows.next().ok_or("short RV64 packet").and_then($convert);
                backend.call_witness(CallRecords::$variant(n, &mut next), $widths?, counts)?
            }};
        }
        let result =
            match numeric_profile(self.profile) {
                Some(k @ Kind::Swap256) => stream_fixed!(
                    Swap,
                    Swap256,
                    |c| Ok(c.swap_record()),
                    numeric::copy_storage_widths(k)
                ),
                Some(k @ Kind::ReverseCopy32) => {
                    stream_fixed!(
                        Reverse,
                        ReverseCopy32,
                        |c| Ok(*c),
                        numeric::copy_storage_widths(k)
                    )
                }
                Some(k @ Kind::ShortReverse) => {
                    stream_fixed!(
                        Reverse,
                        ShortReverse,
                        |c| Ok(*c),
                        numeric::copy_storage_widths(k)
                    )
                }
                Some(k @ Kind::Uint256MulLo) => {
                    stream_fixed!(Multiply, Uint256MulLo, |c| Ok(*c), fixed::device_widths(k))
                }
                Some(k @ Kind::ShortMulLo) => {
                    stream_fixed!(Multiply, ShortMulLo, |c| Ok(*c), fixed::device_widths(k))
                }
                Some(k @ Kind::Shift256) => {
                    stream_fixed!(Shift, Shift256, |c| Ok(*c), fixed::device_widths(k))
                }
                Some(k @ Kind::ShortShift) => {
                    stream_fixed!(Shift, ShortShift, |c| Ok(*c), fixed::device_widths(k))
                }
                Some(k @ Kind::Uint256DivRem) => {
                    stream_fixed!(Division, Uint256DivRem, |c| Ok(*c), fixed::device_widths(k))
                }
                Some(k @ Kind::ProjectedDivRem) => {
                    stream_fixed!(Division, ProjectedDivRem, |c| Ok(*c), fixed::device_widths(k))
                }
                Some(Kind::MemcpyStream) => {
                    let parts = slices(chunks, range, |d| {
                        if let Data::Memory(v) = d {
                            Some(v)
                        } else {
                            None
                        }
                    })?;
                    let calls = parts.iter().flat_map(|s| s.iter());
                    let n = calls.clone().map(|c| c.row_count()).sum();
                    let mut next = |rows: &mut [rv64::witness::CopyChunk]| {
                        numeric::fill_stream_records(calls.clone(), rows)
                    };
                    backend.call_witness(
                        CallRecords::StreamCopy(n, &mut next),
                        numeric::stream_storage_widths(),
                        counts,
                    )?
                }
                Some(k @ (Kind::EqIsZero256 | Kind::AddSubCmp256)) => {
                    let parts = slices(chunks, range, |d| {
                        if let Data::Aligned(v) = d {
                            Some(v)
                        } else {
                            None
                        }
                    })?;
                    let n = parts.iter().map(|s| s.len()).sum();
                    let mut rows = parts.iter().flat_map(|s| s.iter());
                    let mut next = || rows.next().copied().ok_or("short aligned packet");
                    let input = if k == Kind::EqIsZero256 {
                        CallRecords::StreamEquality(n, &mut next)
                    } else {
                        CallRecords::StreamAddCmp(n, &mut next)
                    };
                    backend.call_witness(
                        input,
                        fixed::aligned_widths(k).ok_or("invalid aligned profile")?,
                        counts,
                    )?
                }
                Some(Kind::KeccakSponge) => {
                    let parts = slices(chunks, range, |d| {
                        if let Data::Sponge(v) = d {
                            Some(v)
                        } else {
                            None
                        }
                    })?;
                    let n = parts.iter().map(|s| s.len()).sum();
                    let links = self.sponge_links.as_ref().map(|l| &l.rows);
                    let mut rows = parts.iter().flat_map(|s| s.iter());
                    let mut next =
                        || rows.next().ok_or("short sponge packet")?.device_record(links);
                    backend.call_witness(
                        CallRecords::StreamSponge(n, &mut next),
                        sponge::storage_widths(),
                        counts,
                    )?
                }
                _ if self.profile == Profile::Keccak => {
                    let parts = slices(chunks, range, |d| {
                        if let Data::Keccak(v) = d {
                            Some(v)
                        } else {
                            None
                        }
                    })?;
                    let n = parts.iter().map(|s| s.len()).sum();
                    let mut rows = parts.iter().flat_map(|s| s.iter());
                    let mut next = || Ok(rows.next().ok_or("short Keccak packet")?.device_record());
                    backend.call_witness(
                        CallRecords::StreamKeccak(n, &mut next),
                        keccak_controller::storage_widths(),
                        counts,
                    )?
                }
                _ => return Err("invalid RV64 CUDA call source"),
            };
        result.map(Some).ok_or("RV64 CUDA call writer declined its declared profile")
    }
}

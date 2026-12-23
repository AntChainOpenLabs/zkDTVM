//! Streaming CUDA Twist prover for instruction-ordered register files.
use crate::{
    eq_basis::EqPyramid,
    pcs_config::{BackendChallenge as E, BackendVal as F},
    row_eval::{basis::round_upload, numerics::Terminal},
};
use cuda_kernels::{
    cudart::{allocation::DeviceAllocation, error::cuda_check},
    matrix::{PackedBacking, PackedMatrix},
    ops::terminal::{
        twist_batch_round_cuda, twist_fill_val_table_cuda, twist_histogram_cuda,
        twist_register_prefix_cuda, twist_selector_pairs_cuda, twist_suffix_scan_cuda,
    },
};
use p3_field::{AbstractExtensionField, AbstractField, Field, PrimeField32};
use p3_matrix::Matrix;
use prover_core::engine::{
    backend::TwistInput,
    multilinear::eq_table,
    raw::Rows,
    sumcheck::SumcheckTranscript,
    twist::{
        self, bind_round, checked, initial_write, selectors, start, Claims, Proof, ADDRESS_BITS,
        MAIN_WIDTH, READ_PORTS, READ_ROUND_VALUES, REGISTERS, WORD_LIMBS, WRITE_FACTORS,
        WRITE_ROUND_VALUES, WRITE_TABLE_COLUMNS,
    },
};
use std::sync::Arc;

const GRAIN: usize = 256;
const EVENT_PLANES: usize = 1 + (READ_PORTS + 1) * WORD_LIMBS / 2;
const READ_FACTORS: usize = ADDRESS_BITS + 1;
const READ_TABLE_COLUMNS: usize = 1 + READ_FACTORS * READ_PORTS;

// These dimensions must match the CUDA layouts in open/twist.cu.
const _: () = {
    assert!(EVENT_PLANES == 9 && MAIN_WIDTH == 41);
    assert!(READ_TABLE_COLUMNS == 19 && WRITE_TABLE_COLUMNS == 7);
};

fn eq_bit(target: E, value: E) -> E {
    target * value + (E::one() - target) * (E::one() - value)
}

fn read_time_message(
    samples: &[E],
    skip: usize,
    target: E,
    suffix: E,
    claim: E,
) -> [E; READ_ROUND_VALUES] {
    if suffix.is_zero() {
        return [E::zero(); READ_ROUND_VALUES];
    }
    let mut values = [E::zero(); READ_ROUND_VALUES];
    for (i, &sample) in samples.iter().enumerate() {
        values[i + usize::from(i >= skip)] = sample;
    }
    let weights = [suffix * (E::one() - target), suffix * target];
    values[skip] = (claim - weights[1 - skip] * values[1 - skip]) * weights[skip].inverse();
    // Six affine factors. The seventh finite difference vanishes before EQ.
    let [a, b, c, d, e, f, g, _] = values;
    values[7] = a
        + (g - b) * F::from_canonical_u32(7)
        + (c - f) * F::from_canonical_u32(21)
        + (e - d) * F::from_canonical_u32(35);
    for (i, value) in values.iter_mut().enumerate() {
        *value *= suffix * eq_bit(target, E::from_canonical_usize(i));
    }
    values
}

fn write_time_message(samples: &[E], claim: E) -> [E; WRITE_ROUND_VALUES] {
    let mut values = [E::zero(); WRITE_ROUND_VALUES];
    values[0] = samples[0];
    values[1] = claim - values[0];
    values[2..].copy_from_slice(&samples[1..]);
    values
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TwistWeights {
    values: [E; READ_PORTS],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TwistSelectors {
    bit: [[E; 2]; ADDRESS_BITS],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TwistQuarterWeights {
    weight: [E; 4],
    word_high: [[E; 4]; WORD_LIMBS - 1],
    selector: [TwistSelectors; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TwistAddressWeights {
    values: [E; REGISTERS],
}

#[repr(u32)]
#[derive(Clone, Copy)]
enum Round {
    Read0,
    Read1,
    ReadQuarter,
    ReadTable,
    ReadFold,
    Write0,
    Write1,
    WriteQuarter,
    WriteTable,
    WriteFold,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct EventRows {
    data: *const u32,
    height: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RoundJob {
    events: EventRows,
    raw_time: *const E,
    eq: *const std::ffi::c_void,
    // Per-member scratch shared by rounds zero and one on the same stream.
    coefficients: *mut E,
    eta: [E; WORD_LIMBS - 1],
    challenge: E,
    weights: TwistWeights,
    selectors: TwistSelectors,
    quarter: TwistQuarterWeights,
    skip: u32,
}

impl TwistQuarterWeights {
    fn new(r: E, s: E, eta: [E; WORD_LIMBS - 1], selectors: TwistSelectors) -> Self {
        let one = E::one();
        let weight = [(one - r) * (one - s), (one - r) * s, r * (one - s), r * s];
        Self {
            weight,
            word_high: eta.map(|e| weight.map(|w| w * e)),
            selector: weight
                .map(|w| TwistSelectors { bit: selectors.bit.map(|pair| pair.map(|v| v * w)) }),
        }
    }
}

struct Member {
    time: Vec<E>,
    address: [E; ADDRESS_BITS],
    proof: Proof<E>,
    read_point: Vec<E>,
    write_point: Vec<E>,
    claim: E,
    suffix: E,
}

fn address_rounds(
    histogram: &mut [E],
    tape: &mut impl SumcheckTranscript<E>,
    claim: &mut E,
) -> Result<([[E; 3]; ADDRESS_BITS], [E; ADDRESS_BITS]), &'static str> {
    let mut address = Vec::with_capacity(ADDRESS_BITS);
    let mut address_rounds = [[E::zero(); 3]; ADDRESS_BITS];
    // The CUDA histogram has already subtracted the observed word
    // from every writer column. The separate linear part is identically zero.
    let bilinear = histogram;
    // Both axes bind the same challenge. Store B_ij+B_ji once off diagonal.
    for i in 0..REGISTERS {
        for j in i + 1..REGISTERS {
            let transpose = bilinear[j * REGISTERS + i];
            bilinear[i * REGISTERS + j] += transpose;
        }
    }
    for (round, message) in address_rounds.iter_mut().enumerate() {
        let half = REGISTERS >> (round + 1);
        let mut m = [E::zero(); 3];
        for k in 0..half {
            let j = k + half;
            let b00 = bilinear[k * REGISTERS + k];
            let cross = bilinear[k * REGISTERS + j];
            let b11 = bilinear[j * REGISTERS + j];
            m[0] -= b00;
            m[1] -= b11;
            m[2] += cross.double() - b00 - b11.double().double();
        }
        *message = m;
        let r = bind_round(message, claim, tape, &mut checked)?;
        address.push(r);
        if half == 1 {
            break;
        }
        for k in 0..half {
            for j in k..half {
                let ix = k * REGISTERS + j;
                let low = bilinear[ix];
                let high = bilinear[ix + half * (REGISTERS + 1)];
                let mut cross = bilinear[ix + half];
                if k != j {
                    cross += bilinear[j * REGISTERS + k + half];
                }
                let s = cross - low;
                bilinear[ix] = low + r * (s - low + r * (high - s));
            }
        }
    }
    Ok((address_rounds, address.try_into().unwrap()))
}

impl Terminal<'_> {
    pub fn prove_twist(
        &self,
        rows: Rows<'_, F, crate::device::CudaResident>,
        first: usize,
        initial: &[[F; WORD_LIMBS]; REGISTERS],
        final_: &[[F; WORD_LIMBS]; REGISTERS],
        tape: &mut impl SumcheckTranscript<E>,
    ) -> Result<(Proof<E>, Claims<E>), &'static str> {
        let input = TwistInput { rows, initial, final_ };
        Ok(self.prove_twist_batch(&[input], first, std::slice::from_mut(tape))?.pop().unwrap())
    }

    pub(crate) fn prove_twist_batch(
        &self,
        mut group: &[TwistInput<'_, crate::device::CudaResident>],
        first: usize,
        mut tapes: &mut [impl SumcheckTranscript<E>],
    ) -> Result<Vec<(Proof<E>, Claims<E>)>, &'static str> {
        assert_eq!(group.len(), tapes.len());
        let mut proofs = Vec::with_capacity(group.len());
        while let Some(input) = group.first() {
            let height = input.rows.height();
            if !height.is_power_of_two() {
                return Err("Twist Main height");
            }
            if height < 2 * GRAIN || matches!(input.rows, Rows::Compressed(_)) {
                let tape = &mut tapes[0];
                let proof = match input.rows {
                    Rows::Resident(m) => {
                        let matrix = Self::original(m).to_cpu(self.stream, self.pool);
                        twist::prove_original(
                            height,
                            |r, c| matrix.get(r, first + c),
                            input.initial,
                            input.final_,
                            tape,
                        )
                    }
                    rows => twist::prove_original(
                        height,
                        |r, c| rows.get(r, first + c),
                        input.initial,
                        input.final_,
                        tape,
                    ),
                }?;
                proofs.push(proof);
                group = &group[1..];
                tapes = &mut tapes[1..];
                continue;
            }
            let free = self
                .pool
                .fast_available_bytes()
                .map_err(|_| "CUDA Twist batch capacity")?
                .min(self.bytes);
            // The read peak retains the suffix EQ table and events while
            // the quarter table folds into the next generation. The raw
            // time table retires at the quarter and fits in that envelope.
            let read_fold = READ_TABLE_COLUMNS * (height / 4 + height / 8);
            let per_member = (height - 1 + read_fold) * size_of::<E>()
                + height * EVENT_PLANES * size_of::<u32>()
                + (12 << 20);
            let mut remaining = free.saturating_sub(free / 8);
            let count = group
                .iter()
                .take_while(|member| {
                    member.rows.height() == height && !matches!(member.rows, Rows::Compressed(_))
                })
                .take_while(|member| {
                    let packed = match member.rows {
                        Rows::Packed(source) => source.widths[first..first + MAIN_WIDTH]
                            .iter()
                            .map(|&width| {
                                prover_core::engine::raw::plane_bytes(
                                    width.into(),
                                    source.stored + 1,
                                ) + 3
                            })
                            .sum(),
                        _ => 0,
                    };
                    let Some(next) = remaining.checked_sub(per_member + packed) else {
                        return false;
                    };
                    remaining = next;
                    true
                })
                .count()
                .max(1);
            let (chunk, rest) = tapes.split_at_mut(count);
            proofs.extend(self.prove_twist_gpu(&group[..count], first, chunk)?);
            group = &group[count..];
            tapes = rest;
        }
        Ok(proofs)
    }

    fn twist_matrix(
        &self,
        rows: Rows<'_, F, crate::device::CudaResident>,
        first_col: usize,
    ) -> Result<(Arc<PackedMatrix<F>>, u32), &'static str> {
        match rows {
            Rows::Resident(m) => Ok((Self::original(m), first_col as u32)),
            Rows::Packed(m) => {
                let stride = m.stored + 1;
                let widths = m.widths[first_col..first_col + MAIN_WIDTH].to_vec();
                let mut slice_bytes = Vec::new();
                for (i, &w) in widths.iter().enumerate() {
                    let align = if w == 0 { 4 } else { (w as usize).min(4) };
                    while slice_bytes.len() % align != 0 {
                        slice_bytes.push(0);
                    }
                    let src_off = m.offsets[first_col + i];
                    let len = prover_core::engine::raw::plane_bytes(w.into(), stride);
                    slice_bytes.extend_from_slice(&m.bytes[src_off..src_off + len]);
                }
                let dev = DeviceAllocation::from_host_staged(&slice_bytes, self.stream, self.pool)
                    .map_err(|_| "CUDA Twist packed upload")?;
                let matrix = PackedMatrix::new(
                    PackedBacking::Device(dev),
                    m.height,
                    m.stored,
                    widths,
                    self.stream,
                    self.pool,
                );
                Ok((Arc::new(matrix), 0))
            }
            Rows::Compressed(_) => unreachable!(),
        }
    }

    fn twist_round(
        &self,
        phase: Round,
        jobs: &[RoundJob],
        descriptors: &DeviceAllocation<RoundJob>,
        half: usize,
        blocks: usize,
        input: Option<&DeviceAllocation<E>>,
        out: &DeviceAllocation<E>,
    ) -> Result<(), &'static str> {
        round_upload(self, descriptors, jobs)?;
        cuda_check(unsafe {
            twist_batch_round_cuda(
                phase as u32,
                descriptors.as_ptr().cast(),
                jobs.len() as u32,
                half as u32,
                blocks as u32,
                input.map_or(std::ptr::null(), |v| v.as_ptr().cast()),
                out.as_mut_ptr().cast(),
                self.stream.as_raw(),
            )
        })
        .map_err(|_| "CUDA Twist batch round")
    }

    fn prove_twist_gpu(
        &self,
        group: &[TwistInput<'_, crate::device::CudaResident>],
        first: usize,
        tapes: &mut [impl SumcheckTranscript<E>],
    ) -> Result<Vec<(Proof<E>, Claims<E>)>, &'static str> {
        const MAX_BLOCKS: usize = 2048;
        const READ_POINTS: usize = READ_ROUND_VALUES - 2;
        const WRITE_POINTS: usize = WRITE_ROUND_VALUES - 1;
        const READ_COEFFICIENTS: usize = READ_POINTS * READ_PORTS * 40 * 40;
        const COEFFICIENTS: usize = READ_COEFFICIENTS + WRITE_POINTS * REGISTERS * REGISTERS;
        const _: () = assert!(READ_POINTS == 6 && WRITE_POINTS == 7);

        let height = group[0].rows.height();
        let log_h = height.ilog2() as usize;
        let grains = height / GRAIN;
        let blocks = grains.div_ceil(8).min(512);
        let terms = REGISTERS * REGISTERS;
        let count = group.len();
        let owners = group
            .iter()
            .map(|m| self.twist_matrix(m.rows, first))
            .collect::<Result<Vec<_>, _>>()?;
        let mut events_owned = Vec::with_capacity(count);
        let mut prefixes = Vec::with_capacity(count);
        let mut pyramids = Vec::with_capacity(count);
        let mut times = Vec::with_capacity(count);
        let mut jobs = Vec::with_capacity(count);
        let histograms = self.alloc::<E>(count * blocks * terms)?;
        let words = |r: &[[F; WORD_LIMBS]; REGISTERS]| {
            r.map(|v| {
                v.into_iter().rev().fold(0u64, |a, x| (a << 16) | u64::from(x.as_canonical_u32()))
            })
        };
        for (i, ((owner, col), input)) in owners.iter().zip(group).enumerate() {
            let main = owner.device_view().ok_or("CUDA Twist packed view")?.raw;
            let (eta, values, time) = start(log_h, &mut tapes[i]);
            let weights = TwistWeights { values };
            let eq = EqPyramid::new_suffix(self, &time[1..])?;
            let before = self.alloc::<u64>(grains * REGISTERS)?;
            let events = self.alloc::<u32>(height * EVENT_PLANES)?;
            let grain_bits = log_h - GRAIN.ilog2() as usize;
            let high_eq = EqPyramid::new_inclusive(self, &time[..grain_bits])?;
            let low_eq = eq_table(&time[grain_bits..]);
            let low_weights = self.upload(
                values.iter().flat_map(|w| low_eq.iter().map(move |e| *e * *w)).collect::<Vec<_>>(),
            )?;
            let initial = self.upload(words(input.initial))?;
            let writes = self.alloc::<u64>((grains + 1) * REGISTERS)?;
            let prefix = |scratch, bytes: &mut usize| {
                cuda_check(unsafe {
                    twist_register_prefix_cuda(
                        scratch,
                        bytes,
                        main,
                        *col,
                        GRAIN as u32,
                        grains as u32,
                        initial.as_ptr(),
                        writes.as_mut_ptr(),
                        before.as_mut_ptr(),
                        events.as_mut_ptr(),
                        self.stream.as_raw(),
                    )
                })
                .map_err(|_| "CUDA Twist register prefixes")
            };
            let mut bytes = 0;
            prefix(std::ptr::null_mut(), &mut bytes)?;
            let scratch = self.alloc::<u8>(bytes)?;
            prefix(scratch.as_mut_ptr().cast(), &mut bytes)?;
            cuda_check(unsafe {
                twist_histogram_cuda(
                    events.as_ptr(),
                    grains as u32,
                    blocks as u32,
                    before.as_ptr(),
                    low_weights.as_ptr().cast(),
                    high_eq.layer_ptr(grain_bits),
                    (&eta as *const E).cast(),
                    histograms.as_mut_ptr().add(i * blocks * terms).cast(),
                    self.stream.as_raw(),
                )
            })
            .map_err(|_| "CUDA Twist address histogram")?;
            jobs.push(RoundJob {
                events: EventRows { data: events.as_ptr(), height: height as u32 },
                eta: [eta, eta.square(), eta.cube()],
                weights,
                skip: 0,
                challenge: E::zero(),
                raw_time: std::ptr::null(),
                eq: std::ptr::null(),
                coefficients: std::ptr::null_mut(),
                selectors: TwistSelectors::default(),
                quarter: TwistQuarterWeights::default(),
            });
            events_owned.push(events);
            times.push(time);
            prefixes.push(before);
            pyramids.push(eq);
        }
        let mut hist = self.sums(&histograms, blocks, count * terms)?;
        drop(histograms);
        let mut members = Vec::with_capacity(count);
        let mut tables = Vec::with_capacity(count);
        let mut coefficients = Vec::with_capacity(count);
        for (i, (time, before)) in times.into_iter().zip(prefixes).enumerate() {
            let mut claim = E::zero();
            let (rounds, address) =
                address_rounds(&mut hist[i * terms..(i + 1) * terms], &mut tapes[i], &mut claim)?;
            let j = &mut jobs[i];
            j.selectors = TwistSelectors { bit: selectors(&address) };
            let pairs = self.alloc::<E>(COEFFICIENTS)?;
            cuda_check(unsafe {
                twist_selector_pairs_cuda(
                    (&j.selectors as *const TwistSelectors).cast(),
                    (&j.weights as *const TwistWeights).cast(),
                    u32::from(!time[0].is_zero()),
                    pairs.as_mut_ptr().cast(),
                    self.stream.as_raw(),
                )
            })
            .map_err(|_| "CUDA Twist selector pairs")?;
            j.coefficients = pairs.as_mut_ptr();
            coefficients.push(pairs);
            let addr = TwistAddressWeights { values: eq_table(&address).try_into().unwrap() };
            let val = self.alloc::<E>(height)?;
            cuda_check(unsafe {
                twist_fill_val_table_cuda(
                    j.events.data,
                    grains as u32,
                    before.as_ptr().cast(),
                    j.eta.as_ptr().cast(),
                    (&addr as *const TwistAddressWeights).cast(),
                    val.as_mut_ptr().cast(),
                    self.stream.as_raw(),
                )
            })
            .map_err(|_| "CUDA Twist val_table")?;
            j.raw_time = val.as_ptr();
            tables.push(val);
            let proof = Proof {
                address: rounds,
                read_rounds: Vec::with_capacity(log_h),
                write_rounds: Vec::with_capacity(log_h),
                read_state: E::zero(),
                read_ports: [[E::zero(); READ_FACTORS]; READ_PORTS],
                write_port: [E::zero(); WRITE_FACTORS],
            };
            members.push(Member {
                time,
                address,
                proof,
                claim,
                suffix: E::one(),
                read_point: Vec::with_capacity(log_h),
                write_point: Vec::with_capacity(log_h),
            });
        }

        let partial = self.alloc::<E>(count * WRITE_POINTS * MAX_BLOCKS)?;
        let descriptors = self.alloc::<RoundJob>(count)?;
        for read in [true, false] {
            let cols = if read { READ_TABLE_COLUMNS } else { WRITE_TABLE_COLUMNS };
            let points = if read { READ_POINTS } else { WRITE_POINTS };
            let mut folded = None;
            let mut rows = height;
            let mut round = 0;
            loop {
                let half = rows / 2;
                let blocks = half.div_ceil(256).min(MAX_BLOCKS);
                for (i, (j, m)) in jobs.iter_mut().zip(&members).enumerate() {
                    if read {
                        j.eq = pyramids[i].layer_ptr(half.ilog2() as usize);
                        j.skip = u32::from(!m.time[round].is_zero());
                    }
                }
                let phase = match (read, round) {
                    (true, 0) => Round::Read0,
                    (true, 1) => Round::Read1,
                    (true, _) => Round::ReadTable,
                    (false, 0) => Round::Write0,
                    (false, 1) => Round::Write1,
                    (false, _) => Round::WriteTable,
                };
                self.twist_round(
                    phase,
                    &jobs,
                    &descriptors,
                    half,
                    blocks,
                    folded.as_ref(),
                    &partial,
                )?;
                let values = self.sums(&partial, blocks, count * points)?;
                for (i, samples) in values.chunks_exact(points).enumerate() {
                    let (m, j) = (&mut members[i], &mut jobs[i]);
                    let point = if read {
                        let target = m.time[round];
                        let vs =
                            read_time_message(samples, j.skip as usize, target, m.suffix, m.claim);
                        let r = bind_round(&vs, &mut m.claim, &mut tapes[i], &mut checked)?;
                        m.proof.read_rounds.push(vs);
                        m.suffix *= eq_bit(target, r);
                        m.read_point.push(r);
                        &m.read_point
                    } else {
                        let vs = write_time_message(samples, m.claim);
                        let r = bind_round(&vs, &mut m.claim, &mut tapes[i], &mut checked)?;
                        m.proof.write_rounds.push(vs);
                        m.write_point.push(r);
                        &m.write_point
                    };
                    j.challenge = point[round];
                    if round == 0 {
                        // The raw second round folds the two Boolean selector
                        // rows with weights 1-r, r. Reuse the quarter ABI,
                        // with s=0 placing these weights in slots 0 and 2.
                        j.quarter =
                            TwistQuarterWeights::new(point[0], E::zero(), j.eta, j.selectors);
                    } else if round == 1 {
                        j.quarter =
                            TwistQuarterWeights::new(point[0], point[1], j.eta, j.selectors);
                    }
                }
                if round >= 1 {
                    let next = self.alloc::<E>(count * cols * half)?;
                    let (phase, cells) = match (read, round) {
                        (true, 1) => (Round::ReadQuarter, half),
                        (false, 1) => (Round::WriteQuarter, half),
                        (true, _) => (Round::ReadFold, cols * half),
                        (false, _) => (Round::WriteFold, cols * half),
                    };
                    self.twist_round(
                        phase,
                        &jobs,
                        &descriptors,
                        half,
                        cells.div_ceil(256),
                        folded.as_ref(),
                        &next,
                    )?;
                    folded = Some(next);
                    if round == 1 {
                        tables.clear();
                        if !read {
                            events_owned.clear();
                            coefficients.clear();
                        }
                    }
                }
                rows = half;
                round += 1;
                if round >= 2 && rows <= 64 {
                    break;
                }
            }
            if read {
                pyramids.clear();
            }
            let host = self.read(&folded.take().unwrap())?;
            for (i, columns) in host.chunks_exact(cols * rows).enumerate() {
                let (m, j) = (&mut members[i], &mut jobs[i]);
                if read {
                    let eq = eq_table(&m.time[round..]);
                    let table = (0..rows)
                        .map(|r| {
                            std::array::from_fn(|c| {
                                if c == 0 {
                                    m.suffix * eq[r]
                                } else {
                                    columns[(c - 1) * rows + r]
                                }
                            })
                        })
                        .collect();
                    let (vs, rs, endpoint) =
                        twist::read_time_rounds(table, m.claim, j.weights.values, &mut tapes[i])?;
                    m.proof.read_rounds.extend(vs);
                    m.read_point.extend(rs);
                    m.proof.read_state = endpoint[1];
                    m.proof.read_ports = std::array::from_fn(|p| {
                        let start = 2 + READ_FACTORS * p;
                        endpoint[start..start + READ_FACTORS].try_into().unwrap()
                    });
                    tapes[i].observe(m.proof.read_state);
                    for value in m.proof.read_ports.into_iter().flatten() {
                        tapes[i].observe(value);
                    }
                    let exit_weight = tapes[i].sample();
                    let initial = group[i].initial.map(|v| v.map(E::from_base));
                    let final_ = group[i].final_.map(|v| v.map(E::from_base));
                    m.claim = initial_write(
                        &m.address,
                        j.eta[0],
                        exit_weight,
                        &initial,
                        &final_,
                        m.proof.read_state,
                    );
                    let lt = self.eq(&m.read_point)?;
                    let scan = |scratch, bytes: &mut usize| {
                        cuda_check(unsafe {
                            twist_suffix_scan_cuda(
                                scratch,
                                bytes,
                                lt.as_mut_ptr().cast(),
                                height as u32,
                                (&exit_weight as *const E).cast(),
                                self.stream.as_raw(),
                            )
                        })
                        .map_err(|_| "CUDA Twist reverse time scan")
                    };
                    let mut bytes = 0;
                    scan(std::ptr::null_mut(), &mut bytes)?;
                    let scratch = self.alloc::<u8>(bytes)?;
                    scan(scratch.as_mut_ptr().cast(), &mut bytes)?;
                    j.raw_time = lt.as_ptr();
                    tables.push(lt);
                } else {
                    let table =
                        (0..rows).map(|r| std::array::from_fn(|c| columns[c * rows + r])).collect();
                    let (vs, rs, endpoint) =
                        twist::write_time_rounds(table, m.claim, &mut tapes[i])?;
                    m.proof.write_rounds.extend(vs);
                    m.write_point.extend(rs);
                    m.proof.write_port = endpoint[..WRITE_FACTORS].try_into().unwrap();
                    for value in m.proof.write_port {
                        tapes[i].observe(value);
                    }
                }
            }
        }
        Ok(members
            .into_iter()
            .zip(jobs)
            .map(|(m, j)| {
                let claims = Claims::from_parts(
                    j.eta[0],
                    m.address,
                    m.read_point,
                    m.write_point,
                    m.proof.read_ports,
                    m.proof.write_port,
                );
                (m.proof, claims)
            })
            .collect())
    }
}

#[cfg(test)]
mod tests;

use abi::syscalls::{COMMIT, DEBUG_WRITE, HALT, HINT_LEN, HINT_ORACLE, HINT_READ, PUBLIC_WRITE};

use super::*;
use ::protocol::{
    bus::{BusTuple, EffectTuple, HintFrameTuple},
    interaction::native_request::Relation,
};
use core::mem::offset_of;
use prover_core::engine::global_rows::AdjacentRelation;

pub const LOG_CAPACITY: usize = 18;
pub const OPCODES: [u32; 7] =
    [HALT, PUBLIC_WRITE, DEBUG_WRITE, COMMIT, HINT_LEN, HINT_READ, HINT_ORACLE];

#[derive(Clone, Copy)]
pub struct QueueBuses {
    pub kind: u32,
    pub compression: u32,
}

#[derive(Clone, Debug)]
pub struct QueueHash {
    pub length: u64,
    pub tail: Digest,
}

impl QueueHash {
    pub fn message(&self) -> [u8; 44] {
        let words = queue_node_words(
            &prover_core::schema::manifest::tree::integer::<F>(self.length),
            &self.tail,
        );
        words.map(|value| (value.as_u32() as u16).to_le_bytes()).as_flattened().try_into().unwrap()
    }
}

impl QueueBuses {
    pub(super) fn compress<AB: NativeAirBuilder>(
        self,
        b: &mut AB,
        length: &[AB::VarMaybeExt; 4],
        tail: &[AB::VarMaybeExt; 16],
        digest: &[AB::VarMaybeExt; 16],
        active: AB::VarMaybeExt,
    ) {
        // One keyed BLAKE3 block with CHUNK_START, CHUNK_END and ROOT.
        let key = prover_core::protocol::blake3::Purpose::HintQueue.key_words();
        let key = key.into_iter().flat_map(|word| [word & 65535, word >> 16].map(c::<AB>));
        let message = queue_node_words(length, tail);
        let d = b.lookup_denominator(
            c::<AB>(self.kind),
            [c::<AB>(self.compression)]
                .into_iter()
                .chain(key)
                .chain(message.into_iter().chain(core::iter::repeat_with(|| c::<AB>(0))).take(32))
                .chain([c::<AB>(0), c::<AB>(0), c::<AB>(44), c::<AB>(75)])
                .chain(digest.iter().cloned()),
        );
        b.retain_precomputed(d);
        b.recv(active);
    }
}

#[repr(C)]
#[derive(Clone, Debug, AlignedBorrow)]
pub struct StateCols<T> {
    pub queue: [T; 16],
    pub digest: [[T; 2]; 8],
    pub guest_step: [T; 2],
    pub exit: [T; 2],
    pub halted: T,
}

pub const STATE_WIDTH: usize = size_of::<StateCols<u8>>();
pub const BEFORE: usize = 1;
pub const AFTER: usize = BEFORE + STATE_WIDTH;
pub const REQUIRED_QUEUE_EDGES: usize = AFTER + STATE_WIDTH;
pub const PUBLIC_WIDTH: usize = REQUIRED_QUEUE_EDGES + 4;

fn state_words<T: Clone>(state: &StateCols<T>) -> Vec<T> {
    state
        .queue
        .iter()
        .chain(state.digest.iter().flat_map(|word| word.iter()))
        .cloned()
        .chain(state.guest_step.iter().cloned())
        .chain(state.exit.iter().cloned())
        .chain([state.halted.clone()])
        .collect()
}

fn state(state: &CallState) -> StateCols<F> {
    StateCols {
        queue: state.queue,
        digest: state.digest.map(limbs),
        guest_step: limbs(state.previous_step),
        exit: limbs(state.exit_code),
        halted: F::from_bool(state.halted),
    }
}

#[repr(C)]
#[derive(Clone, Debug, AlignedBorrow)]
pub struct CallCols<T> {
    pub active: T,
    pub prev_active: T,
    pub guest_step: [T; 2],
    pub opcode: T,
    pub arguments: [[T; 4]; 2],
    pub result: [T; 4],
    pub flags: [T; 7],
    pub sponge_root: T,
    pub head_empty: T,
    pub head_length: [T; 4],
    pub tail: [T; 16],
    pub pushes: [T; 4],
    pub query: T,
    pub arg0_aux: T,
    pub id_minus_3_inv: T,
    pub commit_index: [T; 8],
    pub no_pushes: IsZeroOperation<T>,
    pub step_gap: [T; 2],
    pub step_carry: T,
    pub before: StateCols<T>,
    pub after: StateCols<T>,
    pub queue_count_before: [T; 4],
    pub queue_count_after: [T; 4],
    pub queue_count_carry: [T; 3],
}

pub const CALL_WIDTH: usize = size_of::<CallCols<u8>>();
const _: () = {
    assert!(STATE_WIDTH == prover_core::schema::range::INPUT_END_WIDTH);
    assert!(CALL_WIDTH == 151);
};

const BEFORE_STATE: usize = offset_of!(CallCols<u8>, before);
const AFTER_STATE: usize = offset_of!(CallCols<u8>, after);
const BEFORE_COUNT: usize = offset_of!(CallCols<u8>, queue_count_before);
const AFTER_COUNT: usize = offset_of!(CallCols<u8>, queue_count_after);

macro_rules! adjacent {
    ([$($state:literal),*], [$($count:literal),*]) => {
        &[
            $(AdjacentRelation {
                outgoing: &[(AFTER_STATE + $state, 1)],
                incoming: &[(BEFORE_STATE + $state, 1)],
                incoming_constant: 0,
                terminal_zero: false,
            },)*
            $(AdjacentRelation {
                outgoing: &[(AFTER_COUNT + $count, 1)],
                incoming: &[(BEFORE_COUNT + $count, 1)],
                incoming_constant: 0,
                terminal_zero: false,
            },)*
            AdjacentRelation {
                outgoing: &[(offset_of!(CallCols<u8>, active), 1)],
                incoming: &[(offset_of!(CallCols<u8>, prev_active), 1)],
                incoming_constant: 0,
                terminal_zero: false,
            },
        ]
    };
}

pub const CALL_ADJACENT: &[AdjacentRelation] = adjacent!(
    [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
        25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36
    ],
    [0, 1, 2, 3]
);

fn ranges<T: AbstractField>(q: &CallCols<T>, first: T) -> Vec<(T, usize, T)> {
    let mut ranges = Vec::new();
    let quarter = T::from_f(T::F::from_canonical_u8(4).inverse());
    ranges.push((q.arguments[0][0].clone() * quarter, 14, q.flags[5].clone()));
    // The result or second argument already supplies the length in 16-bit limbs.
    // Check length + 3 < 2^31 without reducing the length to one field element.
    ranges.push((
        q.head_length[0].clone() + T::from_canonical_u8(3)
            - T::from_canonical_u32(65536) * q.arg0_aux.clone(),
        16,
        q.query.clone(),
    ));
    ranges.push((q.head_length[1].clone() + q.arg0_aux.clone(), 15, q.query.clone()));
    let oracle = q.flags[6].clone();
    let id = q.arguments[0][0].clone() - T::from_canonical_u32(256) * q.arg0_aux.clone();
    ranges.extend([
        (id.clone() - T::one(), 4, oracle.clone()),
        (T::from_canonical_u32(11) - id, 4, oracle),
    ]);
    for value in q
        .guest_step
        .iter()
        .chain(&q.step_gap)
        .chain(&q.tail)
        .chain(&q.pushes)
        .chain(q.arguments.iter().flatten())
        .chain(&q.result)
    {
        ranges.push((value.clone(), 16, q.active.clone()));
    }
    for (state, sum, gate) in [
        (&q.before, &q.queue_count_before, first),
        (&q.after, &q.queue_count_after, q.active.clone()),
    ] {
        ranges.extend(
            state
                .queue
                .iter()
                .chain(state.digest.iter().flatten())
                .chain(&state.guest_step)
                .chain(&state.exit)
                .chain(sum)
                .map(|value| (value.clone(), 16, gate.clone())),
        );
    }
    ranges
}

#[derive(Clone, Copy)]
pub struct CallsAir {
    pub buses: QueueBuses,
}

impl<F: Field> BaseAir<F> for CallsAir {
    fn width(&self) -> usize {
        CALL_WIDTH
    }
}

impl<AB: NativeAirBuilder> NativeAir<AB> for CallsAir {
    fn width(&self) -> usize {
        CALL_WIDTH
    }
    fn num_public_values(&self) -> usize {
        PUBLIC_WIDTH
    }
    fn required_max_beta_power(&self) -> usize {
        70
    }
    fn build(&self, b: &mut AB) {
        let main = b.main().to_vec();
        let q: &CallCols<AB::VarMaybeExt> = main.as_slice().borrow();
        let public = b.public().iter().cloned().map(Into::into).collect::<Vec<AB::VarMaybeExt>>();
        let has = public[0].clone();
        let first = b.is_first_row();
        let last = b.is_last_row();
        let one = c::<AB>(1);
        for (value, bits, gate) in ranges(q, first.clone() * has.clone()) {
            let opcode = if bits == 16 { ByteOpcode::U16Range } else { ByteOpcode::BitRange };
            let denominator = b.lookup_denominator(
                c::<AB>(InteractionKind::Byte as u32),
                [
                    c::<AB>(opcode as u32),
                    value,
                    c::<AB>(0),
                    c::<AB>(if bits == 16 { 0 } else { bits as u32 }),
                    c::<AB>(0),
                ],
            );
            b.byte_lookup_opcodes(denominator, &[opcode], gate, true);
        }
        // HINT_ORACLE packs the selector below the two length bytes.
        let opcode = ByteOpcode::U8Range;
        let denominator = b.lookup_denominator(
            c::<AB>(InteractionKind::Byte as u32),
            [
                c::<AB>(opcode as u32),
                c::<AB>(0),
                c::<AB>(0),
                q.arg0_aux.clone(),
                q.arguments[0][1].clone(),
            ],
        );
        b.byte_lookup_opcodes(denominator, &[opcode], q.flags[6].clone(), true);
        self.buses.compress(b, &q.head_length, &q.tail, &q.before.queue, q.query.clone());
        let tuple = EffectTuple::rv64(
            q.guest_step.clone(),
            q.opcode.clone(),
            q.arguments[0].clone(),
            q.arguments[1].clone(),
            q.result.clone(),
        );
        b.retain_global_request(
            Relation::InputCall,
            tuple.fields().collect(),
            q.active.clone(),
            true,
        );
        let frame = HintFrameTuple {
            step: q.guest_step.clone(),
            pointer: core::array::from_fn(|i| q.arguments[0][i].clone()),
            length: core::array::from_fn(|i| q.arguments[1][i].clone()),
        };
        b.retain_global_request(
            Relation::HintFrame,
            frame.fields().collect(),
            q.flags[5].clone(),
            false,
        );
        let edge = |offset: [AB::VarMaybeExt; 4], digest: &[AB::VarMaybeExt; 16]| {
            q.guest_step.iter().chain(&q.pushes).chain(&offset).chain(digest).cloned().collect()
        };
        b.retain_request_pair(
            Relation::HintQueueEdge,
            edge(core::array::from_fn(|_| c::<AB>(0)), &q.before.queue),
            edge(q.pushes.clone(), &q.after.queue),
            q.flags[6].clone(),
            true,
        );
        // There is exactly one HALT across all Input packets. A nonempty
        // sponge chain must consume its unique all-zero predecessor.
        b.assert_zero(q.sponge_root.clone() * (q.sponge_root.clone() - q.flags[0].clone()));
        crate::numeric::sponge::idle_edge(
            b,
            core::array::from_fn(|_| c::<AB>(0)),
            q.sponge_root.clone(),
            true,
        );
        for flag in [
            q.active.clone(),
            q.prev_active.clone(),
            q.head_empty.clone(),
            q.query.clone(),
            q.before.halted.clone(),
            q.after.halted.clone(),
            has.clone(),
        ]
        .into_iter()
        .chain(q.flags.iter().cloned())
        .chain(q.commit_index.iter().cloned())
        .chain(q.queue_count_carry.iter().cloned())
        {
            b.assert_zero(flag.clone() * (flag - c::<AB>(1)));
        }
        b.assert_zero(first.clone() * (q.active.clone() - has.clone()));
        b.assert_zero(first.clone() * (q.prev_active.clone() - has));
        b.assert_zero(q.active.clone() * (one.clone() - q.prev_active.clone()));
        let padding = one.clone() - q.active.clone();
        b.assert_eq(q.flags.iter().cloned().sum::<AB::VarMaybeExt>(), q.active.clone());
        b.assert_eq(
            q.opcode.clone(),
            q.flags
                .iter()
                .zip(OPCODES)
                .map(|(flag, code)| flag.clone() * c::<AB>(code))
                .sum::<AB::VarMaybeExt>(),
        );
        let oracle = q.flags[6].clone();
        let id = q.arguments[0][0].clone() - c::<AB>(256) * q.arg0_aux.clone();
        b.assert_eq((id - c::<AB>(3)) * q.id_minus_3_inv.clone(), oracle.clone());
        b.assert_zero((one.clone() - oracle) * q.id_minus_3_inv.clone());
        b.assert_zero(q.active.clone() * q.before.halted.clone());
        // Enforce step = previous + gap + 1 over two 16-bit limbs.
        // The low limb may carry once. The high limb cannot wrap.
        let carry = q.step_carry.clone();
        b.assert_zero(carry.clone() * (carry.clone() - c::<AB>(1)));
        b.assert_zero(
            q.active.clone()
                * (q.before.guest_step[0].clone() + q.step_gap[0].clone() + c::<AB>(1)
                    - q.guest_step[0].clone()
                    - c::<AB>(65536) * carry.clone()),
        );
        b.assert_zero(
            q.active.clone()
                * (q.before.guest_step[1].clone() + q.step_gap[1].clone() + carry
                    - q.guest_step[1].clone()),
        );
        let query = q.flags[4].clone() + q.flags[5].clone();
        b.assert_eq(q.query.clone(), query.clone() - q.head_empty.clone());
        b.assert_zero(q.head_empty.clone() * (c::<AB>(1) - query.clone()));
        b.assert_zero(q.head_empty.clone() * q.flags[5].clone());
        let empty = queue_empty(&mut NativeHasher).expect("canonical queue domain");
        for i in 0..16 {
            b.assert_zero(
                q.head_empty.clone() * (q.before.queue[i].clone() - c::<AB>(empty[i].as_u32())),
            );
            let popped = q.flags[5].clone() * (q.tail[i].clone() - q.before.queue[i].clone());
            b.assert_zero(
                (q.active.clone() - q.flags[6].clone())
                    * (q.after.queue[i].clone() - q.before.queue[i].clone() - popped),
            );
        }
        let len = q.flags[4].clone();
        let read = q.flags[5].clone();
        for i in 0..4 {
            let head = q.head_length[i].clone();
            b.assert_zero(
                len.clone() * (q.result[i].clone() - head.clone())
                    - q.head_empty.clone() * (c::<AB>(65535) - head.clone()),
            );
            b.assert_zero(read.clone() * (q.arguments[1][i].clone() - head));
        }
        let narrow = q.flags[0].clone() + q.flags[3].clone() + q.flags[6].clone();
        for i in 2..4 {
            b.assert_zero(narrow.clone() * q.arguments[0][i].clone());
            b.assert_zero(q.query.clone() * q.head_length[i].clone());
        }
        b.assert_zero(q.query.clone() * q.arg0_aux.clone() * (q.arg0_aux.clone() - one.clone()));
        // A zero-length read does not dereference its destination.
        b.assert_zero(
            read * (q.head_length[0].clone() + q.head_length[1].clone())
                * q.arguments[0][3].clone(),
        );
        let preserved = q.active.clone() - len.clone();
        let selector = q.opcode.clone() - c::<AB>(HINT_LEN) * len;
        b.assert_zero(preserved.clone() * q.result[0].clone() - selector);
        for value in &q.result[1..] {
            b.assert_zero(preserved.clone() * value.clone());
        }
        for value in &q.pushes {
            b.assert_zero((q.active.clone() - q.flags[6].clone()) * value.clone());
        }
        is_zero_op_gate_constraints(
            b,
            q.pushes.iter().cloned().sum(),
            q.no_pushes.inverse.clone(),
            q.no_pushes.result.clone(),
            q.active.clone(),
        );
        for i in 0..16 {
            b.assert_zero(
                q.flags[6].clone()
                    * q.no_pushes.result.clone()
                    * (q.after.queue[i].clone() - q.before.queue[i].clone()),
            );
        }
        b.assert_zero(q.flags[3].clone() * q.arguments[0][1].clone());
        b.assert_eq(q.commit_index.iter().cloned().sum::<AB::VarMaybeExt>(), q.flags[3].clone());
        for i in 0..8 {
            b.assert_zero(
                q.commit_index[i].clone() * (q.arguments[0][0].clone() - c::<AB>(i as u32)),
            );
            for limb in 0..2 {
                b.assert_zero(
                    q.active.clone()
                        * (q.after.digest[i][limb].clone()
                            - q.before.digest[i][limb].clone()
                            - q.commit_index[i].clone()
                                * (q.arguments[1][limb].clone()
                                    - q.before.digest[i][limb].clone())),
                );
            }
        }
        for limb in 0..2 {
            b.assert_zero(
                q.active.clone()
                    * (q.after.exit[limb].clone()
                        - q.before.exit[limb].clone()
                        - q.flags[0].clone()
                            * (q.arguments[0][limb].clone() - q.before.exit[limb].clone())),
            );
        }
        b.assert_zero(
            q.active.clone()
                * (q.after.halted.clone() - q.before.halted.clone() - q.flags[0].clone()),
        );
        for i in 0..2 {
            b.assert_zero(
                q.active.clone() * (q.after.guest_step[i].clone() - q.guest_step[i].clone()),
            );
        }
        // Each oracle contributes its start edge plus one node edge per pushed frame.
        // Complete verification matches this total across the Input packets.
        for limb in 0..4 {
            let carry =
                if limb == 0 { q.flags[6].clone() } else { q.queue_count_carry[limb - 1].clone() };
            let carry_out = q.queue_count_carry.get(limb).cloned().unwrap_or_else(AB::zero_maybe);
            b.assert_zero(
                q.active.clone()
                    * (q.queue_count_before[limb].clone() + q.pushes[limb].clone() + carry
                        - q.queue_count_after[limb].clone()
                        - c::<AB>(65536) * carry_out),
            );
            b.assert_zero(first.clone() * q.queue_count_before[limb].clone());
            b.assert_zero(
                last.clone()
                    * (q.queue_count_after[limb].clone()
                        - public[REQUIRED_QUEUE_EDGES + limb].clone()),
            );
            b.assert_zero(
                padding.clone()
                    * (q.queue_count_after[limb].clone() - q.queue_count_before[limb].clone()),
            );
        }
        for (i, (before, after)) in
            state_words(&q.before).into_iter().zip(state_words(&q.after)).enumerate()
        {
            b.assert_zero(first.clone() * (before.clone() - public[BEFORE + i].clone()));
            b.assert_zero(last.clone() * (after.clone() - public[AFTER + i].clone()));
            b.assert_zero(padding.clone() * (after - before));
        }
    }
}

#[derive(Clone, Debug)]
pub struct Call {
    pub guest_step: u32,
    pub opcode: u32,
    pub arguments: [u64; 2],
    pub result: u64,
    pub sponge_root: bool,
    pub head_empty: bool,
    pub head_length: u64,
    pub tail: Digest,
    pub pushes: u64,
    pub after_queue: Digest,
}

pub struct CallTrace {
    pub rows: CompressedMatrix<F>,
    pub public: Vec<F>,
    pub hashes: Vec<QueueHash>,
}

impl CallsAir {
    pub fn trace(
        &self,
        calls: &[Call],
        before: CallState,
        bytes: &mut impl ByteRecord,
    ) -> Result<CallTrace, &'static str> {
        if calls.len() > 1 << LOG_CAPACITY {
            return Err("Input call capacity");
        }
        let initial = state(&before);
        let mut current = before;
        let mut required_queue_edges = 0u64;
        let mut values = vec![F::zero(); calls.len() * CALL_WIDTH];
        let mut hashes = Vec::new();
        for (row, call) in values.chunks_exact_mut(CALL_WIDTH).zip(calls) {
            let flag = OPCODES
                .iter()
                .position(|&code| code == call.opcode)
                .ok_or("Input syscall opcode")?;
            let step_gap = call
                .guest_step
                .checked_sub(current.previous_step)
                .and_then(|delta| delta.checked_sub(1))
                .ok_or("Input call chronology")?;
            if current.halted {
                return Err("Input call after HALT");
            }
            let read = flag == 5;
            let oracle = flag == 6;
            if call.head_empty && flag != 4 {
                return Err("Input invalid EOF");
            }
            if (read || flag == 4)
                && !call.head_empty
                && call.head_length > abi::consts::MAX_HINT_FRAME_BYTES
            {
                return Err("Input frame too long");
            }
            let expected = match flag {
                4 if call.head_empty => u64::MAX,
                4 => call.head_length,
                _ => u64::from(call.opcode),
            };
            if expected != call.result {
                return Err("Input return mismatch");
            }
            if read {
                if call.arguments[1] != call.head_length {
                    return Err("Input read length");
                }
                Frame {
                    guest_step: call.guest_step,
                    pointer: call.arguments[0],
                    length: call.head_length as u32,
                }
                .validate()?;
            }
            if oracle {
                let arg = u32::try_from(call.arguments[0]).map_err(|_| "Input oracle argument")?;
                abi::OracleId::unpack_arg0(arg).ok_or("Input oracle selector")?;
            }
            if (!oracle && call.pushes != 0)
                || (call.pushes == 0
                    && call.after_queue != if read { call.tail } else { current.queue })
            {
                return Err("Input queue transition");
            }
            let q: &mut CallCols<F> = row.borrow_mut();
            q.active = F::one();
            q.prev_active = F::one();
            q.guest_step = limbs(call.guest_step);
            q.opcode = F::from_canonical_u32(call.opcode);
            q.flags[flag] = F::one();
            q.arguments = call.arguments.map(prover_core::schema::manifest::tree::integer);
            q.result = prover_core::schema::manifest::tree::integer(call.result);
            q.sponge_root = F::from_bool(call.sponge_root);
            q.head_empty = F::from_bool(call.head_empty);
            q.head_length = prover_core::schema::manifest::tree::integer(call.head_length);
            q.tail = call.tail;
            q.pushes = prover_core::schema::manifest::tree::integer(call.pushes);
            q.query = F::from_bool((flag == 4 || flag == 5) && !call.head_empty);
            let arg0 = call.arguments[0];
            q.arg0_aux = F::from_canonical_u32(match flag {
                4 | 5 => u32::from(!call.head_empty && (call.head_length as u16) > 65532),
                6 => u32::from((arg0 >> 8) as u8),
                _ => 0,
            });
            if flag == 6 {
                q.id_minus_3_inv = (F::from_canonical_u8(arg0 as u8) - F::from_canonical_u8(3))
                    .try_inverse()
                    .ok_or("Input oracle selector")?;
            }
            q.no_pushes.populate_from_field_element(q.pushes.iter().copied().sum());
            q.step_gap = limbs(step_gap);
            let low_sum = u32::from(current.previous_step as u16) + u32::from(step_gap as u16) + 1;
            q.step_carry = F::from_canonical_u32(low_sum >> 16);
            q.before = state(&current);
            q.queue_count_before =
                prover_core::schema::manifest::tree::integer(required_queue_edges);
            let before_count = required_queue_edges;
            let mut carry = u64::from(flag == 6);
            required_queue_edges = required_queue_edges
                .checked_add(call.pushes)
                .and_then(|value| value.checked_add(carry))
                .ok_or("Input queue edge total overflow")?;
            q.queue_count_after =
                prover_core::schema::manifest::tree::integer(required_queue_edges);
            for limb in 0..4 {
                carry = (((before_count >> (16 * limb)) & 65535)
                    + ((call.pushes >> (16 * limb)) & 65535)
                    + carry)
                    >> 16;
                if limb < 3 {
                    q.queue_count_carry[limb] = F::from_canonical_u64(carry);
                }
            }
            assert_eq!(carry, 0, "checked Input queue edge total");
            if flag == 3 {
                let (index, word) = rv64::semantics::decoded::commit_digest_word(
                    call.arguments[0],
                    call.arguments[1],
                )
                .ok_or("Input COMMIT index")?;
                q.commit_index[index] = F::one();
                current.digest[index] = word;
            }
            if flag == 0 {
                current.halted = true;
                current.exit_code = rv64::semantics::decoded::halt_exit_code(call.arguments[0])
                    .ok_or("Input HALT exit code exceeds u32")?;
            }
            current.queue = call.after_queue;
            current.previous_step = call.guest_step;
            q.after = state(&current);
            if q.query == F::one() {
                hashes.push(QueueHash { length: call.head_length, tail: call.tail });
            }
        }
        // Publish demand only once all rows passed the fallible checks.
        for (i, row) in values.chunks_exact(CALL_WIDTH).enumerate() {
            let q: &CallCols<F> = row.borrow();
            if q.flags[6] == F::one() {
                bytes.add_u8_range_check(
                    q.arg0_aux.as_u32() as u8,
                    q.arguments[0][1].as_u32() as u8,
                );
            }
            for (value, bits, gate) in ranges(q, F::from_bool(i == 0)) {
                if gate == F::one() {
                    if bits == 16 {
                        bytes.add_u16_range_check(value.as_u32() as u16);
                    } else {
                        bytes.add_bit_range_check(value.as_u32() as u16, bits as u8);
                    }
                }
            }
        }
        let mut public = vec![F::from_bool(!calls.is_empty())];
        public.extend(state_words(&initial));
        public.extend(state_words(&state(&current)));
        public.extend(prover_core::schema::manifest::tree::integer::<F>(required_queue_edges));
        let height = calls.len().max(1).next_power_of_two();
        let mut padding = vec![F::zero(); CALL_WIDTH];
        let pad: &mut CallCols<F> = padding.as_mut_slice().borrow_mut();
        pad.before = state(&current);
        pad.after = pad.before.clone();
        pad.queue_count_before = prover_core::schema::manifest::tree::integer(required_queue_edges);
        pad.queue_count_after = pad.queue_count_before;
        if calls.len() < height {
            let mut first_padding = padding.clone();
            let pad: &mut CallCols<F> = first_padding.as_mut_slice().borrow_mut();
            pad.prev_active = F::from_bool(!calls.is_empty());
            values.extend(first_padding);
        }
        Ok(CallTrace {
            rows: CompressedMatrix::new(
                RowMajorMatrix::new(values, CALL_WIDTH),
                PaddingRow::General(padding),
                height,
            ),
            public,
            hashes,
        })
    }
}

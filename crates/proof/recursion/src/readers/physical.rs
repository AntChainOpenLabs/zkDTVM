//! Native descriptor-tree replay. Header counts select each profile's exact
//! physical interval; every item is reconstructed from authenticated native data.
use crate::{
    dsl::{
        bounded::{Counter, IntegerRecorder},
        circuit::{Input, Variable as V},
        hash::HashRecorder,
    },
    seal::config::{EF, F},
};
use p3_field::{AbstractExtensionField, AbstractField, PrimeField32};
use prover_core::schema::manifest::{
    physical::{self, Header, LEVELS},
    profile::{Profile, COUNT, TAIL_MEMBERS},
    tree::Digest,
    GlobalChallenges,
};
fn input(value: F) -> V {
    V::input(EF::from_base(value), Input::Private)
}
fn constant(value: F) -> V {
    V::constant(EF::from_base(value))
}
pub struct RecordedHeader {
    pub digest: Digest<V>,
    pub counts: [Counter; COUNT],
    pub tail_assignment: [V; TAIL_MEMBERS],
    pub total: Counter,
    pub output: [V; 32],
    pub exit: [V; 4],
    pub lookup_nonce: [V; 2],
}

pub struct RegionalRequest<'a> {
    pub header: &'a Header,
    pub root: Digest,
    total: u16,
    context: Digest,
    challenges: GlobalChallenges<EF>,
}

pub struct MemberContext {
    pub counts: [Counter; COUNT],
    prefixes: [Counter; COUNT],
    pub tail_assignment: [V; TAIL_MEMBERS],
    pub input_count: Counter,
    pub total: Counter,
    pub context: Digest<V>,
    pub challenges: GlobalChallenges<V>,
}

fn prefixes(counts: &[Counter; COUNT]) -> [Counter; COUNT] {
    let mut prefix = Counter::constant(0);
    std::array::from_fn(|i| {
        let previous = prefix.clone();
        prefix = Counter::certified_u16(
            previous.limbs[0] + counts[i].limbs[0],
            (previous.value() + counts[i].value()) as u16,
        );
        previous
    })
}

impl<'a> RegionalRequest<'a> {
    pub fn from_geometry(header: &'a Header) -> Result<Self, &'static str> {
        Ok(Self {
            header,
            root: [F::zero(); 16],
            total: header.total()? as u16,
            context: [F::zero(); 16],
            challenges: GlobalChallenges {
                fingerprints: [(EF::zero(), EF::zero());
                    prover_core::engine::auxiliary::GLOBAL_FINGERPRINTS],
            },
        })
    }

    pub fn new(header: &'a Header, root: Digest) -> Result<Self, &'static str> {
        use prover_core::schema::manifest::tree::NativeHasher;
        let digest = header.digest(&mut NativeHasher)?;
        let base = physical::context(&mut NativeHasher, &digest, &root)?;
        let challenges =
            physical::lookup_challenges(physical::lookup_transcript(&base), header.lookup_nonce)?;
        let context = physical::challenged_context(
            &mut NativeHasher,
            &base,
            physical::field(F::from_canonical_u32(header.lookup_nonce)),
        )?;
        Self::from_commitment(header, root, context, challenges)
    }

    pub fn from_commitment(
        header: &'a Header,
        root: Digest,
        context: Digest,
        challenges: GlobalChallenges<EF>,
    ) -> Result<Self, &'static str> {
        Ok(Self { header, root, total: header.total()? as u16, context, challenges })
    }

    pub fn read_members(&self, profile: Profile, members: u32) -> MemberContext {
        self.read_group(profile, members, false)
    }

    /// WideHigh and ByteMem share the common inputs. Each binds its own
    /// physical prefix and profile count once.
    pub fn read_high_byte_pair(&self) -> MemberContext {
        self.read_group(Profile::WideHigh, 2, true)
    }

    fn read_group(&self, profile: Profile, members: u32, is_high_byte_pair: bool) -> MemberContext {
        let counter =
            |value| Counter::certified_u16(V::input_base(F::from_canonical_u16(value)), value);
        let needed = |p: Profile| {
            p == profile
                || (is_high_byte_pair && p == Profile::ByteMem)
                || p == Profile::Byte
                || (profile == Profile::TailBundle && p.tail_slot().is_some())
        };
        let counts = std::array::from_fn(|i| {
            if i == Profile::TailBundle as usize {
                if profile == Profile::TailBundle {
                    counter(self.header.counts[i])
                } else {
                    Counter::constant(0)
                }
            } else if needed(Profile::ALL[i]) {
                counter(self.header.counts[i])
            } else {
                Counter::constant(0)
            }
        });
        let rank = profile as usize;
        let mut prefixes = std::array::from_fn(|_| Counter::constant(0));
        prefixes[rank] = counter(self.header.counts[..rank].iter().copied().sum());
        if is_high_byte_pair {
            let byte_mem_rank = Profile::ByteMem as usize;
            prefixes[byte_mem_rank] =
                counter(self.header.counts[..byte_mem_rank].iter().copied().sum());
        }
        let tail_assignment = if profile == Profile::TailBundle {
            std::array::from_fn(|i| {
                V::input_base(F::from_canonical_u8(self.header.tail_assignment[i]))
            })
        } else {
            [V::zero(); TAIL_MEMBERS]
        };
        let input_count = if profile.input().is_some() || profile == Profile::TailBundle {
            let slot = Profile::Input.tail_slot().unwrap();
            counter(
                self.header.counts[Profile::Input as usize]
                    + u16::from(self.header.tail_assignment[slot] != 0),
            )
        } else {
            Counter::constant(0)
        };
        let context = self.context.map(V::input_base);
        let (alpha, beta) = self.challenges.fingerprints[0];
        let fingerprint = (V::input(alpha, Input::Private), V::input(beta, Input::Private));
        let challenges = GlobalChallenges {
            fingerprints: [fingerprint; prover_core::engine::auxiliary::GLOBAL_FINGERPRINTS],
        };
        let member = MemberContext {
            counts,
            prefixes,
            tail_assignment,
            input_count,
            total: counter(self.total),
            context,
            challenges,
        };
        let multiplicity = V::from_canonical_u32(members);
        member.bind_common(multiplicity, false);
        if is_high_byte_pair {
            member.bind_profile(Profile::WideHigh, V::one(), false);
            member.bind_profile(Profile::ByteMem, V::one(), false);
        } else {
            member.bind_profile(profile, multiplicity, false);
        }
        member
    }

    pub fn record(
        &self,
        application: Digest,
        integers: &mut IntegerRecorder,
        hash: &mut HashRecorder,
        credit: Option<std::sync::Arc<prover_core::engine::working_set::RecordCredit>>,
    ) -> Result<
        (RecordedHeader, Digest<V>, MemberContext, crate::dsl::system::RecursionProofRecord),
        String,
    > {
        let header = record_header(self.header, application, integers, hash)?;
        let root = self.root.map(V::input_base);
        for word in root {
            integers.range(word, 16)?;
        }
        let (base, context) = record_context(&header, &root, hash)?;
        let (challenges, record) = crate::readers::global::record_lookup_challenges(
            &base,
            header.lookup_nonce,
            65,
            integers.materializes(),
            credit,
        )?;
        let member = MemberContext {
            counts: header.counts.clone(),
            prefixes: prefixes(&header.counts),
            input_count: logical_count(
                &header.counts,
                &header.tail_assignment,
                Profile::Input,
                integers,
            )?,
            tail_assignment: header.tail_assignment,
            total: header.total.clone(),
            context,
            challenges,
        };
        Ok((header, root, member, record))
    }
}

pub fn record_context(
    header: &RecordedHeader,
    root: &Digest<V>,
    hash: &mut HashRecorder,
) -> Result<(Digest<V>, Digest<V>), &'static str> {
    let base = physical::context(hash, &header.digest, root)?;
    let context = physical::challenged_context(hash, &base, header.lookup_nonce)?;
    Ok((base, context))
}

impl MemberContext {
    pub fn byte_scope(
        &self,
        profile: Profile,
        ordinal: &Counter,
        scope: u8,
        active: V,
        integers: &mut IntegerRecorder,
    ) -> Result<V, &'static str> {
        let scope = V::input_base(F::from_canonical_u8(scope));
        integers.range(scope, 5)?;
        let counter = integers.check([scope, V::zero(), V::zero(), V::zero()])?;
        let below = integers.less_than(&counter, &self.counts[Profile::Byte as usize])?;
        (active * (below - V::one())).assert_zero();
        ((V::one() - active) * scope).assert_zero();
        if profile == Profile::Byte {
            counter.assert_equal(ordinal);
        }
        Ok(scope)
    }

    fn bind_common(&self, multiplicity: V, publish: bool) {
        let (alpha, beta) = self.challenges.fingerprints[0];
        let fields = [self.total.limbs[0], self.counts[Profile::Byte as usize].limbs[0]]
            .into_iter()
            .chain(self.context)
            .chain(alpha.limbs())
            .chain(beta.limbs());
        self.bind_fields(0, multiplicity, publish, fields);
    }

    fn bind_profile(&self, profile: Profile, multiplicity: V, publish: bool) {
        let rank = profile as usize;
        self.bind_fields(
            28 + 2 * rank,
            multiplicity,
            publish,
            [self.prefixes[rank].limbs[0], self.counts[rank].limbs[0]],
        );
        let extra = 28 + 2 * COUNT;
        if profile.input().is_some() || profile == Profile::TailBundle {
            self.bind_fields(extra, multiplicity, publish, [self.input_count.limbs[0]]);
        }
        if profile == Profile::TailBundle {
            self.bind_fields(
                extra + 1,
                multiplicity,
                publish,
                self.tail_assignment
                    .into_iter()
                    .chain(Profile::TAIL.map(|p| self.counts[p as usize].limbs[0])),
            );
        }
    }

    fn bind_fields(
        &self,
        offset: usize,
        multiplicity: V,
        publish: bool,
        fields: impl IntoIterator<Item = V>,
    ) {
        use crate::chips::interaction_registry::REGION_REQUEST_SCHEMA;
        for (i, field) in fields.into_iter().enumerate() {
            crate::dsl::circuit::bind_when(
                REGION_REQUEST_SCHEMA,
                publish,
                multiplicity,
                [V::from_canonical_usize(offset + i), field],
            );
        }
    }

    pub fn bind_window(
        &self,
        start: &Counter,
        count: &Counter,
        complete: bool,
        integers: &mut IntegerRecorder,
    ) -> Result<(), &'static str> {
        fn less(
            left: &Counter,
            right: &Counter,
            integers: &mut IntegerRecorder,
        ) -> Result<V, &'static str> {
            let below = left.value() < right.value();
            let flag = V::input_base(F::from_bool(below));
            let delta = V::input_base(F::from_canonical_u16(
                (left.value().abs_diff(right.value()) - u64::from(below)) as u16,
            ));
            (flag * (flag - V::one())).assert_zero();
            integers.range(delta, 16)?;
            ((V::one() - flag.double()) * (left.limbs[0] - right.limbs[0]) - flag - delta)
                .assert_zero();
            Ok(flag)
        }
        let end = integers.add(start, count)?;
        self.bind_common(count.limbs[0], true);
        let mut lo = start.limbs[0];
        for (i, profile) in Profile::ALL.into_iter().chain([Profile::TailBundle]).enumerate() {
            let n = self.counts[i].limbs[0];
            let multiplicity = if complete {
                n
            } else {
                let next = self.prefixes.get(i + 1).unwrap_or(&self.total);
                let at_least_start = Counter::select(less(next, start, integers)?, start, next);
                let before_end = less(&end, &at_least_start, integers)?;
                let hi = Counter::select(before_end, &end, &at_least_start).limbs[0];
                let count = hi - lo;
                lo = hi;
                count
            };
            self.bind_profile(profile, multiplicity, true);
        }
        if !complete {
            (lo - end.limbs[0]).assert_zero();
        }
        Ok(())
    }

    pub fn record_leaf(
        &self,
        profile: Profile,
        ordinal: &Counter,
        descriptor: &[V],
        integers: &mut IntegerRecorder,
        hash: &mut HashRecorder,
    ) -> Result<(Counter, Digest<V>), &'static str> {
        let rank = profile as usize;
        (integers.less_than(ordinal, &self.counts[rank])? - V::one()).assert_zero();
        let prefix = &self.prefixes[rank];
        let value = u16::try_from(ordinal.value() + prefix.value())
            .map_err(|_| "physical leaf position")?;
        let position = Counter::certified_u16(ordinal.limbs[0] + prefix.limbs[0], value);
        let digest = physical::leaf(hash, profile, ordinal.limbs[0], descriptor)?;
        Ok((position, digest))
    }
}

pub fn logical_count(
    physical: &[Counter; COUNT],
    tail_assignment: &[V; TAIL_MEMBERS],
    profile: Profile,
    integers: &mut IntegerRecorder,
) -> Result<Counter, &'static str> {
    let count = &physical[profile as usize];
    let Some(slot) = profile.tail_slot() else {
        return Ok(count.clone());
    };
    let present = V::one() - crate::dsl::bounded::is_zero(tail_assignment[slot]);
    integers.add(count, &Counter::select(present, &Counter::constant(1), &Counter::constant(0)))
}

pub fn record_header(
    header: &Header,
    application: Digest,
    integers: &mut IntegerRecorder,
    hash: &mut HashRecorder,
) -> Result<RecordedHeader, &'static str> {
    let total = header.total()? as u16;
    let counter =
        |value| Counter::certified_u16(V::input_base(F::from_canonical_u16(value)), value);
    let counts = core::array::from_fn(|i| counter(header.counts[i]));
    let total = counter(total);
    for count in &counts {
        integers.range(count.limbs[0], 16)?;
    }
    let sum = counts.iter().map(|count| count.limbs[0]).sum::<V>();
    (sum - total.limbs[0]).assert_zero();
    integers.range(total.limbs[0], 16)?;
    total.limbs[0].inverse_witness();
    let byte = &counts[Profile::Byte as usize];
    byte.limbs[0].inverse_witness();
    integers
        .difference(&Counter::constant(prover_core::schema::range::MAX_BYTE_SCOPES as u64), byte)?;
    let bundles = &counts[Profile::TailBundle as usize];
    integers.difference(&Counter::constant(TAIL_MEMBERS as u64), bundles)?;
    let tail_assignment =
        std::array::from_fn(|i| V::input_base(F::from_canonical_u8(header.tail_assignment[i])));
    for (&assigned, &value) in tail_assignment.iter().zip(&header.tail_assignment) {
        let assigned = Counter::certified_u16(assigned, u16::from(value));
        integers.range(assigned.limbs[0], 6)?;
        integers.difference(bundles, &assigned)?;
    }
    let output = header.output.map(|byte| input(F::from_canonical_u8(byte)));
    let exit = header.exit.to_le_bytes().map(|byte| input(F::from_canonical_u8(byte)));
    for &byte in output.iter().chain(&exit) {
        integers.range(byte, 8)?;
    }
    let digest = physical::header(
        hash,
        &application.map(constant),
        &prover_core::schema::statement::protocol_identity().map(constant),
        &counts.each_ref().map(|count| count.limbs),
        &tail_assignment,
        &total.limbs,
        &output,
        &exit,
    )?;
    let nonce = integers.input(u64::from(header.lookup_nonce));
    integers.difference(&Counter::constant(u64::from(F::ORDER_U32) - 1), &nonce)?;
    let lookup_nonce = [nonce.limbs[0], nonce.limbs[1]];
    Ok(RecordedHeader { digest, counts, tail_assignment, total, output, exit, lookup_nonce })
}
pub fn check_join(
    start: &Counter,
    left: &Counter,
    right: &Counter,
    end: &Counter,
    total: &Counter,
    integers: &mut IntegerRecorder,
) -> Result<(), &'static str> {
    let start = integers.bits(start, LEVELS)?;
    let size = integers.bits(left, LEVELS)?;
    let mut below = V::zero();
    for (offset, bit) in start.into_iter().zip(size) {
        // Alignment to 2*left.count places the left child in the parent's left slot.
        (offset * (V::one() - below)).assert_zero();
        below += bit;
    }
    (below - V::one()).assert_zero();
    integers.less_than(left, right)?.assert_zero();
    let short = integers.less_than(right, left)?;
    for (actual, expected) in end.limbs.into_iter().zip(total.limbs) {
        (short * (actual - expected)).assert_zero();
    }
    Ok(())
}

//! Canonical physical descriptor tree. Early roots and source geometry are
//! committed before global challenges; proof messages and late claims are absent.
use crate::{
    protocol::{hash::BlakePurpose, Val as F},
    schema::manifest::{
        profile::{Profile, COUNT, TAIL_MEMBERS},
        tree::{integer, Digest, Hasher},
    },
};
use p3_field::{AbstractField, PrimeField32};
use serde::{Deserialize, Serialize};
pub const VERSION: u16 = 4;
pub const LEVELS: usize = u16::BITS as usize;
#[derive(Clone, Serialize, Deserialize)]
pub struct Header {
    pub application: Digest,
    pub counts: Vec<u16>,
    /// Zero for an unbundled profile, otherwise the one-based physical bundle
    /// ordinal of its final logical shard. Earlier shards retain their ordinals.
    pub tail_assignment: Vec<u8>,
    pub output: [u8; 32],
    pub exit: u32,
    /// Chosen after every Main root. The manifest header digest excludes it.
    pub lookup_nonce: u32,
}
impl Header {
    pub fn total(&self) -> Result<u64, &'static str> {
        if self.counts.len() != COUNT || self.tail_assignment.len() != TAIL_MEMBERS {
            return Err("physical profile inventory");
        }
        if !(1..=crate::schema::range::MAX_BYTE_SCOPES as u16)
            .contains(&self.counts[Profile::Byte as usize])
        {
            return Err("physical Byte scope count");
        }
        let bundles = self.counts[Profile::TailBundle as usize];
        if usize::from(bundles) > TAIL_MEMBERS
            || self.tail_assignment.iter().any(|&a| u16::from(a) > bundles)
        {
            return Err("physical tail assignment");
        }
        let total = self.counts.iter().copied().map(u64::from).sum();
        if !(1..=u64::from(u16::MAX)).contains(&total) {
            return Err("physical packet count outside request capacity");
        }
        Ok(total)
    }
    pub fn position(&self, profile: Profile, ordinal: u64) -> Result<u64, &'static str> {
        if ordinal
            >= u64::from(*self.counts.get(profile as usize).ok_or("physical profile inventory")?)
        {
            return Err("physical profile ordinal");
        }
        Ok(ordinal + self.counts[..profile as usize].iter().copied().map(u64::from).sum::<u64>())
    }
    pub fn digest(&self, hash: &mut impl Hasher<F>) -> Result<Digest, &'static str> {
        header(
            hash,
            &self.application,
            &crate::schema::statement::protocol_identity(),
            &core::array::from_fn(|i| {
                [F::from_canonical_u16(self.counts[i]), F::zero(), F::zero(), F::zero()]
            }),
            &core::array::from_fn(|i| F::from_canonical_u8(self.tail_assignment[i])),
            &integer(self.total()?),
            &self.output.map(F::from_canonical_u8),
            &self.exit.to_le_bytes().map(F::from_canonical_u8),
        )
    }
}
pub fn header<T: AbstractField + Copy>(
    hash: &mut impl Hasher<T>,
    application: &Digest<T>,
    protocol: &Digest<T>,
    counts: &[[T; 4]; COUNT],
    tail_assignment: &[T; TAIL_MEMBERS],
    total: &[T; 4],
    output: &[T; 32],
    exit: &[T; 4],
) -> Result<Digest<T>, &'static str> {
    let mut words = vec![
        T::from_canonical_u16(0x5048),
        T::from_canonical_u16(VERSION),
        T::from_canonical_usize(COUNT),
    ];
    words.extend(*application);
    words.extend(*protocol);
    // Each count is bounded by the certified u16 total.
    words.extend(counts.iter().map(|count| count[0]));
    words.extend(*tail_assignment);
    words.push(total[0]);
    use crate::schema::statement::pack_bytes;
    words.extend(pack_bytes::<_, 16>(output));
    words.extend(pack_bytes::<_, 2>(exit));
    hash.hash(BlakePurpose::ManifestHeader, &words)
}
pub fn leaf<T: AbstractField + Copy>(
    hash: &mut impl Hasher<T>,
    profile: Profile,
    ordinal: T,
    descriptor: &[T],
) -> Result<Digest<T>, &'static str> {
    let mut words = vec![
        T::from_canonical_u16(0x5044),
        T::from_canonical_u16(VERSION),
        T::from_canonical_u8(profile as u8),
    ];
    words.push(ordinal);
    words.push(T::from_canonical_usize(descriptor.len()));
    words.extend_from_slice(descriptor);
    hash.hash(BlakePurpose::ManifestLeaf, &words)
}

pub fn branch<T: AbstractField + Copy>(
    hash: &mut impl Hasher<T>,
    left_count: T,
    right_count: T,
    left: &Digest<T>,
    right: &Digest<T>,
) -> Result<Digest<T>, &'static str> {
    let mut words = [T::zero(); 36];
    words[..4].copy_from_slice(&[
        T::from_canonical_u16(0x5042),
        T::from_canonical_u16(VERSION),
        left_count,
        right_count,
    ]);
    words[4..20].copy_from_slice(left);
    words[20..].copy_from_slice(right);
    hash.hash(BlakePurpose::ManifestNode, &words)
}

/// Size of the left subtree of a non-leaf canonical tree.
pub fn left_count(count: usize) -> usize {
    1 << (count - 1).ilog2()
}
pub fn context<T: AbstractField + Copy>(
    hash: &mut impl Hasher<T>,
    header: &Digest<T>,
    root: &Digest<T>,
) -> Result<Digest<T>, &'static str> {
    let mut words = vec![T::from_canonical_u16(0x5043), T::from_canonical_u16(VERSION)];
    words.extend(*header);
    words.extend(*root);
    hash.hash(BlakePurpose::RequestContext, &words)
}

pub fn lookup_prefix<T: AbstractField + Copy>(context: &Digest<T>) -> [T; 18] {
    std::array::from_fn(|i| match i {
        0 => T::from_canonical_u32(0x4c5550),
        1 => T::from_canonical_u16(VERSION),
        i => context[i - 2],
    })
}

pub fn lookup_transcript(context: &Digest<F>) -> crate::protocol::transcript::ByteChallenger {
    use crate::{protocol::HartSuite, ProofProtocol};
    use pcs::whir::transcript::CanObserve;

    let mut tape = HartSuite::default().challenger();
    for word in lookup_prefix(context) {
        tape.observe(word);
    }
    tape
}

pub fn lookup_challenges(
    mut tape: crate::protocol::transcript::ByteChallenger,
    nonce: u32,
) -> Result<crate::schema::manifest::GlobalChallenges<crate::protocol::Challenge>, &'static str> {
    use crate::{engine::auxiliary::GLOBAL_FINGERPRINTS, schema::range::NATIVE_POW_BITS};
    use pcs::whir::transcript::{CanSample, GrindingChallenger};

    if nonce >= F::ORDER_U32 || !tape.check_witness(NATIVE_POW_BITS, F::from_canonical_u32(nonce)) {
        return Err("native lookup proof of work");
    }
    let fingerprint = (tape.sample(), tape.sample());
    Ok(crate::schema::manifest::GlobalChallenges {
        fingerprints: [fingerprint; GLOBAL_FINGERPRINTS],
    })
}

pub fn challenged_context<T: AbstractField + Copy>(
    hash: &mut impl Hasher<T>,
    context: &Digest<T>,
    nonce: [T; 2],
) -> Result<Digest<T>, &'static str> {
    let mut words = vec![T::from_canonical_u16(0x5057), T::from_canonical_u16(VERSION)];
    words.extend(*context);
    words.extend(nonce);
    hash.hash(BlakePurpose::RequestContext, &words)
}
/// Every registry slot binds its presence, original height and physical rank.
/// The trusted key binds names, widths, live maps and immutable P authority.
pub fn descriptor<T: AbstractField + Copy>(
    authority: &Digest<T>,
    roots: &[Digest<T>],
    public: &[[T; 2]],
    sources: &[[T; 3]],
    byte_scope: T,
) -> Vec<T> {
    let mut words = Vec::with_capacity(descriptor_fields(roots.len(), public.len(), sources.len()));
    words.extend([T::from_canonical_u16(0x5053), T::from_canonical_u16(VERSION)]);
    words.extend(*authority);
    words.push(byte_scope);
    words.extend(integer::<T>(roots.len() as u64));
    words.extend(roots.iter().flatten().copied());
    words.extend(integer::<T>(public.len() as u64));
    words.extend(public.iter().flatten().copied());
    words.extend(integer::<T>(sources.len() as u64));
    words.extend(sources.iter().flatten().copied());
    words
}
pub const fn descriptor_fields(roots: usize, public: usize, sources: usize) -> usize {
    31 + 16 * roots + 2 * public + 3 * sources
}

/// Bundle slots follow the application-pinned logical registry. Its key
/// includes each source's AIR and fixed preprocessing, so the slot identifies
/// both. Absent slots contribute zero metadata and no rows or PCS claims.
pub fn tail_descriptor<T: AbstractField + Copy>(
    application: &Digest<T>,
    root: &Digest<T>,
    members: impl IntoIterator<Item = T>,
) -> Vec<T> {
    let mut words = vec![T::from_canonical_u16(0x5442), T::from_canonical_u16(VERSION)];
    words.extend(*application);
    words.extend(*root);
    words.extend(members);
    words
}

pub fn field(value: F) -> [F; 2] {
    let value = value.as_canonical_u32();
    [F::from_canonical_u16(value as u16), F::from_canonical_u16((value >> 16) as u16)]
}

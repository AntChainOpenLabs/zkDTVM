//! Canonical manifest of the original commitments.
use super::super::unit::NativeCommitFacts;
use crate::{bridge::FragmentWork, packet::Registry, unit::TailMember};
use p3_field::AbstractField;
use prover_core::{
    protocol::Val as F,
    schema::manifest::{
        physical::{self, Header},
        profile::{Profile, COUNT, TAIL_MEMBERS},
        tree::{Digest, NativeHasher},
    },
};

pub struct Entry {
    pub profile: Profile,
    pub ordinal: u64,
    leaf: Digest,
    pub members: Vec<TailMember>,
    pub(super) fragment_work: Option<FragmentWork>,
    pub(super) descriptor: Vec<F>,
}

#[derive(Default)]
pub struct Originals {
    pub entries: Vec<Entry>,
}

impl Originals {
    pub fn publish(
        &mut self,
        registry: &Registry,
        profile: Profile,
        ordinal: u64,
        facts: &NativeCommitFacts,
        members: Vec<TailMember>,
        fragment_work: Option<FragmentWork>,
    ) -> Result<(), String> {
        let descriptor = registry.descriptor_for(profile, facts, &members)?;
        let ordinal_word =
            F::from_canonical_u16(u16::try_from(ordinal).map_err(|_| "native profile ordinal")?);
        let leaf = physical::leaf(&mut NativeHasher, profile, ordinal_word, &descriptor)?;
        self.entries.push(Entry { profile, ordinal, leaf, members, fragment_work, descriptor });
        Ok(())
    }

    pub fn manifest(
        &mut self,
        application: Digest,
        output: [u8; 32],
        exit: u32,
    ) -> Result<(Header, Digest), String> {
        self.entries.sort_by_key(|e| (e.profile, e.ordinal));
        let mut counts = vec![0u16; COUNT];
        for entry in &self.entries {
            let count = &mut counts[entry.profile as usize];
            if entry.ordinal != u64::from(*count) {
                return Err("native physical ordinal gap/duplicate".into());
            }
            *count = count.checked_add(1).ok_or("native physical profile overflow")?;
        }
        let mut tail_assignment = vec![0; TAIL_MEMBERS];
        for bundle in self.entries.iter().filter(|item| item.profile == Profile::TailBundle) {
            let slot =
                u8::try_from(bundle.ordinal + 1).map_err(|_| "native tail bundle ordinal")?;
            for member in &bundle.members {
                let assigned = &mut tail_assignment
                    [member.profile.tail_slot().ok_or("native tail profile")?];
                if *assigned != 0 || member.ordinal != u64::from(counts[member.profile as usize]) {
                    return Err("native tail logical coverage".into());
                }
                *assigned = slot;
            }
        }
        let header = Header { application, counts, tail_assignment, output, exit, lookup_nonce: 0 };
        header.total()?;
        let root = crate::unit::physical_root(&self.entries, &|entry| entry.leaf)?;
        Ok((header, root))
    }
}

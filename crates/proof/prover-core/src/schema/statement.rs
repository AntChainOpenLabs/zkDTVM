//! Native public statement with little-endian digest and exit limbs.
use crate::{
    protocol::{
        hash::{digest_limbs, BlakePurpose},
        ConfigClass, Val,
    },
    schema::manifest::tree::{Digest, Hasher, NativeHasher},
};
use p3_field::{AbstractField, PrimeField32};
use serde::{Deserialize, Serialize};
use zkdtvm_verifier::StatementSlots;

pub const VERSION: u16 = 1;
pub const OUTPUT: usize = StatementSlots::OUTPUT;
pub const APPLICATION: usize = StatementSlots::APPLICATION;
pub const FOLD_KEY: usize = StatementSlots::FOLD_KEY;
pub const CONTEXT: usize = StatementSlots::CONTEXT;
pub const NODE: usize = StatementSlots::NODE;
pub const VERSION_COLUMN: usize = StatementSlots::VERSION;
pub const STAGE_COLUMN: usize = StatementSlots::STAGE;
pub const COMPLETE: usize = StatementSlots::COMPLETE;
pub const EXIT: usize = StatementSlots::EXIT;
pub const DIGEST: usize = StatementSlots::DIGEST;
pub const WIDTH: usize = StatementSlots::WIDTH;

pub fn pack_bytes<T: AbstractField + Copy, const N: usize>(bytes: &[T]) -> [T; N] {
    debug_assert_eq!(bytes.len(), 2 * N);
    let high = T::from_canonical_u16(256);
    core::array::from_fn(|i| bytes[2 * i] + high * bytes[2 * i + 1])
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Stage {
    Bridge,
    Fold,
    Apex,
    Seal,
}
impl Stage {
    pub fn tag(self) -> u16 {
        match self {
            Self::Bridge => 0,
            Self::Fold => 1,
            Self::Apex => 2,
            Self::Seal => 3,
        }
    }
    pub fn from_tag(value: u16) -> Result<Self, &'static str> {
        match value {
            0 => Ok(Self::Bridge),
            1 => Ok(Self::Fold),
            2 => Ok(Self::Apex),
            3 => Ok(Self::Seal),
            _ => Err("statement stage"),
        }
    }
    pub fn class(self) -> ConfigClass {
        match self {
            Self::Bridge | Self::Fold => ConfigClass::Recursive,
            Self::Apex => ConfigClass::Apex,
            Self::Seal => ConfigClass::Seal,
        }
    }
    pub fn complete(self) -> bool {
        matches!(self, Self::Apex | Self::Seal)
    }
    pub fn purpose(self) -> BlakePurpose {
        if self == Self::Seal {
            BlakePurpose::Root
        } else {
            BlakePurpose::Statement
        }
    }
}

/// The public-field form of the protocol identity uses little-endian 16-bit limbs.
pub fn protocol_identity() -> Digest {
    digest_limbs(&crate::protocol::protocol_id())
}

pub fn digest_words<T: AbstractField + Copy>(
    stage: Stage,
    body: &[T],
) -> Result<Vec<T>, &'static str> {
    if body.len() != DIGEST {
        return Err("statement body width");
    }
    let mut words = vec![
        T::from_canonical_u16(0x5356),
        T::from_canonical_u16(VERSION),
        T::from_canonical_u16(stage.tag()),
        T::from_canonical_usize(WIDTH),
    ];
    words.extend(protocol_identity().map(|f| T::from_canonical_u32(f.as_canonical_u32())));
    words.extend_from_slice(&body[..FOLD_KEY]);
    if stage == Stage::Fold {
        words.extend_from_slice(&body[FOLD_KEY..CONTEXT]);
    }
    if stage != Stage::Seal {
        words.extend_from_slice(&body[CONTEXT..VERSION_COLUMN]);
    }
    words.extend_from_slice(&body[VERSION_COLUMN..]);
    Ok(words)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Statement {
    pub output: [u8; 32],
    pub application: Digest,
    pub fold_key: Digest,
    pub context: Digest,
    pub node: Digest,
    pub stage: Stage,
    pub exit_code: u32,
    pub digest: Digest,
}
impl Statement {
    pub fn fields(&self) -> [Val; WIDTH] {
        let mut fields = [Val::zero(); WIDTH];
        fields[OUTPUT..APPLICATION].copy_from_slice(&digest_limbs(&self.output));
        for (offset, digest) in [
            (APPLICATION, self.application),
            (FOLD_KEY, self.fold_key),
            (CONTEXT, self.context),
            (NODE, self.node),
            (DIGEST, self.digest),
        ] {
            fields[offset..offset + 16].copy_from_slice(&digest);
        }
        fields[VERSION_COLUMN] = Val::from_canonical_u16(VERSION);
        fields[STAGE_COLUMN] = Val::from_canonical_u16(self.stage.tag());
        fields[COMPLETE] = Val::from_bool(self.stage.complete());
        fields[EXIT] = Val::from_canonical_u16(self.exit_code as u16);
        fields[EXIT + 1] = Val::from_canonical_u16((self.exit_code >> 16) as u16);
        fields
    }
    pub fn refresh_digest(&mut self) -> Result<(), &'static str> {
        self.digest = NativeHasher
            .hash(self.stage.purpose(), &digest_words(self.stage, &self.fields()[..DIGEST])?)?;
        Ok(())
    }
    /// Format and hash validation only. Native/member admission and complete
    /// execution/coverage must be proved by the stage's trusted circuit.
    pub fn validate(&self) -> Result<(), &'static str> {
        let fields = self.fields();
        for &word in &fields[APPLICATION..EXIT] {
            u16::try_from(word.as_canonical_u32()).map_err(|_| "statement u16")?;
        }
        if self.stage != Stage::Fold && self.fold_key != [Val::zero(); 16] {
            return Err("non-Fold threaded key");
        }
        if self.stage == Stage::Seal
            && (self.context != [Val::zero(); 16] || self.node != [Val::zero(); 16])
        {
            return Err("Seal private state mask");
        }
        let expected = NativeHasher
            .hash(self.stage.purpose(), &digest_words(self.stage, &fields[..DIGEST])?)?;
        if expected != self.digest {
            return Err("statement digest");
        }
        Ok(())
    }
    pub fn from_fields(fields: &[Val]) -> Result<Self, &'static str> {
        if fields.len() != WIDTH || fields[VERSION_COLUMN] != Val::from_canonical_u16(VERSION) {
            return Err("statement width/version");
        }
        let word = |f: Val| u16::try_from(f.as_canonical_u32()).map_err(|_| "statement limb");
        let stage = Stage::from_tag(
            u16::try_from(fields[STAGE_COLUMN].as_canonical_u32())
                .map_err(|_| "statement stage")?,
        )?;
        if fields[COMPLETE] != Val::from_bool(stage.complete()) {
            return Err("statement completion role");
        }
        let statement = Self {
            output: fields[OUTPUT..APPLICATION]
                .iter()
                .copied()
                .map(word)
                .collect::<Result<Vec<_>, _>>()?
                .into_iter()
                .flat_map(u16::to_le_bytes)
                .collect::<Vec<_>>()
                .try_into()
                .unwrap(),
            application: fields[APPLICATION..APPLICATION + 16].try_into().unwrap(),
            fold_key: fields[FOLD_KEY..FOLD_KEY + 16].try_into().unwrap(),
            context: fields[CONTEXT..CONTEXT + 16].try_into().unwrap(),
            node: fields[NODE..NODE + 16].try_into().unwrap(),
            stage,
            exit_code: u32::from(word(fields[EXIT])?) | u32::from(word(fields[EXIT + 1])?) << 16,
            digest: fields[DIGEST..].try_into().unwrap(),
        };
        statement.validate()?;
        Ok(statement)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terminal_statement_matches_portable_verifier_encoding() {
        let output = core::array::from_fn(|i| (i * 15) as u8);
        let application = core::array::from_fn(|i| (255 - i * 7) as u8);
        let packed = zkdtvm_verifier::digest_limbs(&output);
        let zero = [Val::zero(); 16];
        let mut statement = Statement {
            output,
            application: zkdtvm_verifier::digest_limbs(&application).map(Val::from_canonical_u16),
            fold_key: zero,
            context: zero,
            node: zero,
            stage: Stage::Seal,
            exit_code: 0,
            digest: zero,
        };
        statement.refresh_digest().unwrap();
        let fields = statement.fields();
        assert_eq!(fields[OUTPUT..APPLICATION], packed.map(Val::from_canonical_u16));
        let mut hash = blake3::Hasher::new_derive_key(zkdtvm_verifier::ROOT_CONTEXT);
        for field in [0x5356u16, VERSION, 3, WIDTH as u16] {
            hash.update(&field.to_le_bytes());
        }
        hash.update(&crate::protocol::protocol_id());
        hash.update(&output);
        hash.update(&application);
        for field in [VERSION, 3, 1, 0, 0] {
            hash.update(&field.to_le_bytes());
        }
        let expected = zkdtvm_verifier::digest_limbs(hash.finalize().as_bytes());
        assert_eq!(fields[DIGEST..], expected.map(Val::from_canonical_u16));
    }
}

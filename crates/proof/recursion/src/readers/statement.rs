//! Public binding for the native CPU statement encoding. Complete execution/coverage
//! is the calling stage program's obligation; this owner fixes field meanings,
//! canonical byte/limb ranges, role completion, private masking and SELF/ROOT.
use crate::{
    dsl::{
        bounded::IntegerRecorder,
        circuit::{self, Variable as V},
        hash::HashRecorder,
    },
    seal::config::F,
};
use p3_field::{AbstractExtensionField, AbstractField, PrimeField32};
use prover_core::schema::{
    manifest::tree::{Digest, Hasher, NativeHasher},
    statement::{self, Stage, Statement},
};

pub struct Variables {
    pub output: [V; 16],
    pub application: Digest<V>,
    pub fold_key: Digest<V>,
    pub context: Digest<V>,
    pub node: Digest<V>,
    pub exit: [V; 2],
}
impl Variables {
    pub fn bind(
        self,
        stage: Stage,
        integers: &mut IntegerRecorder,
        hash: &mut HashRecorder,
    ) -> Result<Statement, &'static str> {
        let mut fields = vec![V::zero(); statement::WIDTH];
        fields[statement::OUTPUT..statement::APPLICATION].copy_from_slice(&self.output);
        for (offset, digest) in [
            (statement::APPLICATION, self.application),
            (statement::FOLD_KEY, self.fold_key),
            (statement::CONTEXT, self.context),
            (statement::NODE, self.node),
        ] {
            for word in digest {
                integers.range(word, 16)?;
            }
            fields[offset..offset + 16].copy_from_slice(&digest);
        }
        for value in self.output.into_iter().chain(self.exit) {
            integers.range(value, 16)?;
        }
        if stage != Stage::Fold {
            for word in self.fold_key {
                word.assert_zero();
            }
        }
        if stage == Stage::Seal {
            for word in self.context.into_iter().chain(self.node) {
                word.assert_zero();
            }
        }
        fields[statement::VERSION_COLUMN] = V::from_canonical_u16(statement::VERSION);
        fields[statement::STAGE_COLUMN] = V::from_canonical_u16(stage.tag());
        fields[statement::COMPLETE] = V::from_bool(stage.complete());
        fields[statement::EXIT..statement::DIGEST].copy_from_slice(&self.exit);
        let digest = hash.hash(
            stage.purpose(),
            &statement::digest_words(stage, &fields[..statement::DIGEST])?,
        )?;
        fields[statement::DIGEST..].copy_from_slice(&digest);
        for (index, &value) in fields.iter().enumerate() {
            circuit::bind_public(index, value);
        }
        let mut literal = fields
            .into_iter()
            .map(|v| {
                let value = v.value();
                let base: &[F] = value.as_base_slice();
                if base[1..].iter().any(|f| f.as_canonical_u32() != 0) {
                    return Err("public value extension limb");
                }
                Ok(base[0])
            })
            .collect::<Result<Vec<_>, _>>()?;
        if !integers.materializes() {
            let words = statement::digest_words(stage, &literal[..statement::DIGEST])?;
            let digest = NativeHasher.hash(stage.purpose(), &words)?;
            literal[statement::DIGEST..].copy_from_slice(&digest);
        }
        Statement::from_fields(&literal)
    }
}

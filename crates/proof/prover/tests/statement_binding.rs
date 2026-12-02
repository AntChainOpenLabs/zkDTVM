//! Exercise the public statement circuit and statement codec together.
use p3_field::{AbstractExtensionField, AbstractField};
use prover_core::{
    protocol::{hash::BlakePurpose, Challenge as E},
    schema::{
        manifest::tree::{Hasher, NativeHasher},
        statement::{self, Stage},
    },
};
use recursion::{
    dsl::{
        bounded::IntegerRecorder,
        circuit::{self, Input, Variable as V},
        hash::HashRecorder,
    },
    readers::statement::Variables,
    seal::config::F,
};

#[test]
fn statement_circuit_and_codec_roundtrip() {
    for stage in [Stage::Bridge, Stage::Seal] {
        let mut authority = None::<circuit::Program>;
        for case in 0..2u16 {
            let application = statement::protocol_identity();
            let context = if stage == Stage::Seal { [F::zero(); 16] } else { application };
            let node = if stage == Stage::Seal {
                [F::zero(); 16]
            } else {
                NativeHasher
                    .hash(BlakePurpose::ManifestNode, &[F::from_canonical_u16(case), F::one()])
                    .unwrap()
            };
            let (program, witness, public) = circuit::compile(|| {
                let input = |f| V::input(E::from_base(f), Input::Private);
                let mut integers = IntegerRecorder::default();
                let mut hash = HashRecorder::new(0);
                let public = Variables {
                    output: core::array::from_fn(|i| input(F::from_canonical_u16(case + i as u16))),
                    application: application.map(input),
                    fold_key: [V::zero(); 16],
                    context: context.map(input),
                    node: node.map(input),
                    exit: [V::zero(); 2],
                }
                .bind(stage, &mut integers, &mut hash)
                .unwrap();
                public
            });
            assert_eq!(program.first_failed_equation(&witness), None);
            if let Some(trusted) = &authority {
                assert_eq!(program, *trusted);
            } else {
                authority = Some(program.clone());
            }
            let fields = public.fields();
            assert_eq!(fields.len(), statement::WIDTH);
            assert_eq!(statement::Statement::from_fields(&fields).unwrap(), public);
        }
    }
}

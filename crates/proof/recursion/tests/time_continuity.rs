//! Arithmetic replay public binding.
use p3_field::{AbstractField, Field};
use p3_matrix::Matrix;
use recursion::{
    chips::{
        interaction_full_air::record_check::{check_row_public, Key},
        RecursionAirRows,
    },
    seal::config::F,
};
use std::collections::BTreeMap;

#[test]
fn replay_result_is_bound_to_the_outer_public_statement() {
    use recursion::{
        chips::machine::{VerificationAir, VerifierProgram},
        dsl::circuit::{self, bind_public, Input, Variable},
        seal::config::EF,
    };
    use std::sync::Arc;
    let (program, witness, ()) = circuit::compile(|| {
        let value = Variable::input(EF::from_canonical_u32(17), Input::Private);
        bind_public(3, value);
    });
    let record = program.record(&witness);
    let vp = VerifierProgram::for_arithmetic(Arc::new(program.clone()));
    let airs = VerificationAir::arithmetic_registry(&program);
    let mut public = vec![F::zero(); ::protocol::RECURSION_NUM_PV_ELTS];
    public[3] = F::from_canonical_u32(17);
    let check = |public: &[F]| {
        let mut residual = BTreeMap::<Key, F>::new();
        for air in airs.iter().filter(|a| a.included(&record)) {
            let trace = air.generate_trace(&record);
            let prep = air.generate_preprocessed_trace(&vp);
            for i in 0..trace.total_height {
                let fixed = prep.as_ref().map(|m| m.row_slice(i).to_vec()).unwrap_or_default();
                let (bad, terms) = check_row_public(air, &trace.row_slice(i), &fixed, public);
                assert_eq!(bad, 0);
                for (k, m) in terms {
                    if !m.is_zero() {
                        *residual.entry(k).or_default() += m;
                    }
                }
            }
        }
        residual.values().all(|m| m.is_zero())
    };
    assert!(check(&public));
    public[3] += F::one();
    assert!(!check(&public));
}

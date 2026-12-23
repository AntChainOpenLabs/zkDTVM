//! Exact bounded accounts and Input queue coverage share the global
//! original-row reduction and its continuing transcript.
use crate::{
    engine::{global_rows::Site, sumcheck::SumcheckTranscript},
    schema::summary::ACCOUNT_COUNT,
};
use p3_field::{AbstractField, ExtensionField, PrimeField32};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CountProof {
    pub counts: [[u64; 2]; ACCOUNT_COUNT],
    pub input_actual: u64,
}
#[derive(Clone)]
pub struct Weights<E> {
    accounts: [[E; 2]; ACCOUNT_COUNT],
    tally: E,
    pub rho: E,
    pub initial: E,
}
impl<E: AbstractField + Copy> Weights<E> {
    pub fn coefficient(&self, site: &Site<E>) -> E {
        site.account().map_or(E::zero(), |(a, s)| self.accounts[a][s])
            + if site.tally() { self.tally } else { E::zero() }
    }
}
pub fn bounds<E: AbstractField + Copy>(
    sites: &[Site<E>],
) -> Result<([[u64; 2]; ACCOUNT_COUNT], u64), &'static str> {
    let mut counts = [[0u64; 2]; ACCOUNT_COUNT];
    let mut tally = 0u64;
    for site in sites {
        if site.height >= u64::BITS as usize {
            return Err("member count bound overflow");
        }
        let bound = 1u64 << site.height;
        if let Some((a, s)) = site.account() {
            counts[a][s] = counts[a][s].checked_add(bound).ok_or("member count bound overflow")?;
        }
        if site.tally() {
            tally = tally.checked_add(bound).ok_or("queue tally bound overflow")?;
        }
    }
    Ok((counts, tally))
}
pub fn collect_from<F: PrimeField32, E: ExtensionField<F>>(
    sites: &[Site<E>],
    count: impl Fn(usize) -> Result<u64, &'static str>,
) -> Result<CountProof, &'static str> {
    let (bounds, tally_bound) = bounds(sites)?;
    let mut result = CountProof { counts: [[0; 2]; ACCOUNT_COUNT], input_actual: 0 };
    for (i, site) in sites.iter().enumerate() {
        if site.account().is_none() && !site.tally() {
            continue;
        }
        let total = count(i)?;
        if let Some((a, s)) = site.account() {
            result.counts[a][s] =
                result.counts[a][s].checked_add(total).ok_or("member integer count overflow")?;
        }
        if site.tally() {
            result.input_actual =
                result.input_actual.checked_add(total).ok_or("queue tally overflow")?;
        }
    }
    debug_assert!(
        validate_totals::<F>(bounds, tally_bound, &result).is_ok(),
        "member integer bound"
    );
    Ok(result)
}
pub fn begin<E: AbstractField + Copy>(
    proof: &CountProof,
    t: &mut impl SumcheckTranscript<E>,
) -> Weights<E> {
    begin_encoded(
        &proof.counts.map(|pair| pair.map(crate::schema::manifest::tree::integer::<E>)),
        &crate::schema::manifest::tree::integer(proof.input_actual),
        &proof.counts.map(|pair| pair.map(E::from_canonical_u64)),
        E::from_canonical_u64(proof.input_actual),
        t,
    )
}
pub fn begin_encoded<E: AbstractField + Copy>(
    counts: &[[[E; 4]; 2]; ACCOUNT_COUNT],
    tally: &[E; 4],
    scalars: &[[E; 2]; ACCOUNT_COUNT],
    tally_scalar: E,
    t: &mut impl SumcheckTranscript<E>,
) -> Weights<E> {
    t.observe(E::from_canonical_u32(0x4a4743));
    t.observe(E::one());
    for &limb in counts.iter().flatten().flatten().chain(tally) {
        t.observe(limb);
    }
    let accounts = core::array::from_fn(|_| core::array::from_fn(|_| t.sample()));
    let eta = t.sample();
    let rho = t.sample();
    let initial = accounts.iter().zip(scalars).map(|(w, c)| w[0] * c[0] + w[1] * c[1]).sum::<E>()
        + eta * tally_scalar;
    Weights { accounts, tally: eta, rho, initial }
}
pub type Encoded<E> = ([[[E; 4]; 2]; ACCOUNT_COUNT], [E; 4], [[E; 2]; ACCOUNT_COUNT], E);

pub fn needed<E: AbstractField + Copy>(sites: &[Site<E>]) -> bool {
    sites.iter().any(|site| site.account().is_some() || site.tally())
}

pub fn validate<F: PrimeField32, E: AbstractField + Copy>(
    sites: &[Site<E>],
    proof: &CountProof,
) -> Result<(), &'static str> {
    let (bounds, tally) = bounds(sites)?;
    validate_totals::<F>(bounds, tally, proof)
}

fn validate_totals<F: PrimeField32>(
    bounds: [[u64; 2]; ACCOUNT_COUNT],
    tally: u64,
    proof: &CountProof,
) -> Result<(), &'static str> {
    if bounds
        .iter()
        .flatten()
        .chain(core::iter::once(&tally))
        .any(|&b| b >= u64::from(F::ORDER_U32))
        || bounds.iter().flatten().zip(proof.counts.iter().flatten()).any(|(&b, &v)| v > b)
        || proof.input_actual > tally
    {
        return Err("member integer bound");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        engine::global_rows::{Affine, Column, Numerator},
        protocol::{Challenge as E, Val as F},
    };

    use p3_field::AbstractExtensionField;
    use p3_matrix::{compressed::CompressedMatrix, dense::RowMajorMatrix, Matrix};
    fn column(source: usize, column: usize) -> Affine<E> {
        Affine { constant: E::zero(), terms: vec![(Column { source, column }, E::one())] }
    }
    #[test]
    fn selector_products_preserve_original_source_authentication() {
        let denominators =
            core::array::from_fn(|_| Affine { constant: E::one(), terms: Vec::new() });
        let sites = vec![
            Site {
                relation: 3,
                height: 3,
                activation: vec![column(0, 0), column(0, 1)],
                numerator: Numerator::Active { negative: false },
                denominators,
            },
            Site {
                relation: 10,
                height: 0,
                activation: vec![column(1, 0)],
                numerator: Numerator::Active { negative: false },
                denominators: core::array::from_fn(|_| Affine {
                    constant: E::one(),
                    terms: Vec::new(),
                }),
            },
        ];
        let a = CompressedMatrix::from_full_matrix_no_padding(RowMajorMatrix::new(
            [1, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 1, 1].map(F::from_canonical_u32).to_vec(),
            2,
        ));
        let c =
            CompressedMatrix::from_full_matrix_no_padding(RowMajorMatrix::new(vec![F::one()], 1));
        let sources = [&a, &c];
        let proof = collect_from::<F, E>(&sites, |i| {
            let site = &sites[i];
            let forms = site.forms();
            Ok((0..1 << site.height)
                .map(|row| {
                    let values = forms
                        .iter()
                        .map(|form| {
                            form.evaluate(|c| E::from_base(sources[c.source].get(row, c.column)))
                        })
                        .collect::<Vec<_>>();
                    let count = site.unsigned(&values);
                    let limbs: &[F] = count.as_base_slice();
                    u64::from(limbs[0].as_canonical_u32())
                })
                .sum())
        })
        .unwrap();
        assert_eq!(proof.counts[0], [3, 0]);
        assert_eq!(proof.counts[4], [1, 0]);
    }
}

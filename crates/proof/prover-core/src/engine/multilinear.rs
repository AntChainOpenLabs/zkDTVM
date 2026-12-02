//! Multilinear equality weights and adjacent-pair folding.

use p3_field::AbstractField;

pub fn eq<E: AbstractField + Copy>(a: &[E], b: &[E]) -> E {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(&a, &b)| a * b + (E::one() - a) * (E::one() - b)).product()
}

pub fn eq_table<E: AbstractField + Copy>(point: &[E]) -> Vec<E> {
    let mut values = vec![E::one()];
    for &r in point {
        let mut next = Vec::with_capacity(values.len() * 2);
        for value in values {
            next.extend([value * (E::one() - r), value * r]);
        }
        values = next;
    }
    values
}

pub fn fold<E: AbstractField + Copy>(values: &mut Vec<E>, challenge: E) {
    let half = values.len() / 2;
    for i in 0..half {
        values[i] = values[2 * i] + challenge * (values[2 * i + 1] - values[2 * i]);
    }
    values.truncate(half);
}

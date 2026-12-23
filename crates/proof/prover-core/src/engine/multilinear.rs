//! Multilinear equality weights and adjacent-pair folding.

use p3_field::{AbstractField, Field};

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

// Keep the generic table's operation order for symbolic circuit recording.
pub(crate) fn numeric_eq_table<E: Field>(point: &[E]) -> Vec<E> {
    assert!(point.len() < usize::BITS as usize);
    let mut values = Vec::with_capacity(1 << point.len());
    values.push(E::one());
    // Prepend each bit so the first coordinate remains the most significant.
    for &r in point.iter().rev() {
        expand_eq(&mut values, r);
    }
    values
}

pub(super) fn expand_eq<E: Field>(values: &mut Vec<E>, r: E) {
    for i in 0..values.len() {
        let high = values[i] * r;
        values[i] -= high;
        values.push(high);
    }
}

pub fn fold<E: AbstractField + Copy>(values: &mut Vec<E>, challenge: E) {
    let half = values.len() / 2;
    for i in 0..half {
        values[i] = values[2 * i] + challenge * (values[2 * i + 1] - values[2 * i]);
    }
    values.truncate(half);
}

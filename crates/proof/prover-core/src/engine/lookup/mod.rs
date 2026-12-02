/// Whole padded inventory envelope shared by native and pre-trace admission.
/// Weighted buses also require their own complete-node integer bounds.
#[derive(Debug, Default, Clone, Copy)]
pub struct LookupBudget {
    pub total: u64,
}

impl LookupBudget {
    pub fn add<F: p3_field::PrimeField32>(
        &mut self,
        sites: usize,
        log_height: usize,
    ) -> Result<(), &'static str> {
        let height = u32::try_from(log_height)
            .ok()
            .and_then(|h| 1u64.checked_shl(h))
            .ok_or("lookup height overflow")?;
        self.total = (sites as u64)
            .checked_mul(height)
            .and_then(|n| self.total.checked_add(n))
            .ok_or("lookup count overflow")?;
        if self.total >= u64::from(F::ORDER_U32) {
            return Err("lookup multiplicity budget exceeded");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::KoalaBear as F;
    use crate::*;

    #[test]
    fn complete_provider_and_all_padded_consumers_share_the_integer_budget() {
        let mut budget = LookupBudget::default();
        budget.add::<F>(1353, 20).unwrap();
        assert_eq!(budget.total, 1353 * (1 << 20));
        // The cap is a consequence of the actual sites, independent of honest rows.
        assert!(LookupBudget::default().add::<F>(1353, 21).is_err());
        // Other families contribute to the same sum.
        budget.add::<F>(8, 20).unwrap();
        assert!(budget.add::<F>(700, 20).is_err());
        assert!(LookupBudget::default().add::<F>(1, usize::MAX).is_err());
        assert!(LookupBudget::default().add::<F>(usize::MAX, 63).is_err());
    }
}

//! RV64IM trace and AIR definitions for the Hart execution proof.

#![allow(
    clippy::new_without_default,
    clippy::field_reassign_with_default,
    clippy::unnecessary_cast,
    clippy::cast_abs_to_unsigned,
    clippy::default_constructed_unit_structs
)]

pub mod alu;
pub mod bytes;
pub mod gadgets;
pub mod precompiles;
pub mod utils;

pub mod cpu;
pub mod hash;
pub mod input;
pub mod numeric;
pub mod ram;
pub mod relations {
    pub use ::protocol::interaction::native_request::Relation;
}
pub mod static_provider;

use crate::precompiles::direct::jumpdest;

pub fn row_adjacency(names: &[String]) -> Vec<prover_core::engine::global_rows::Adjacency> {
    use prover_core::engine::global_rows::Adjacency;
    names
        .iter()
        .enumerate()
        .filter_map(|(rank, name)| {
            let relations = match name.as_str() {
                cpu::NAME => cpu::ADJACENT,
                cpu::FULL_NAME => cpu::FULL_ADJACENT,
                ram::NAME => ram::access::ADJACENT,
                ram::ORIGIN_NAME => ram::ADJACENT,
                "InputCalls" => input::CALL_ADJACENT,
                jumpdest::NAME => numeric::jumpdest::ADJACENT,
                "MemcpyStream" => numeric::ADJACENT,
                _ => return None,
            };
            Some(Adjacency { rank, stride_log: 0, relations })
        })
        .collect()
}

#[derive(Clone, Copy)]
pub struct SourceProfile {
    pub mandatory: bool,
    pub maximum_height: usize,
    pub exact_height: Option<usize>,
}

#[cfg(test)]
mod wide_geometry;

#[cfg(test)]
mod tests {
    use super::*;
    use ::protocol::interaction::native_request::{CPU_ROWS_SLOT, RAM_LEDGER_SLOT};
    use prover_core::{Chip, Val};

    #[test]
    fn blake2f_private_lookup_budgets() {
        let sources = numeric::NumericAir::all(numeric::Kind::Blake2f);
        assert_eq!(sources.len(), 2);
        for source in sources {
            let chip = Chip::<_, Val>::new_terminal(source);
            let program = chip.terminal_program();
            assert_eq!(program.private_lookup_slots(), 4);
            let sends = program
                .lookups
                .iter()
                .filter(|lookup| !lookup.request && !lookup.request_byte && lookup.send)
                .count();
            assert_eq!(sends, 2);
            assert!(
                program.lookup_key_degree() <= prover_core::schema::range::MAX_NATIVE_KEY_DEGREE
            );
        }
    }

    #[test]
    fn native_lookup_budgets_follow_the_registered_sources() {
        for full in [false, true] {
            let chip = Chip::<_, Val>::new_terminal(cpu::Air { full, ..cpu::Air::default() });
            let program = chip.terminal_program();
            assert_eq!(program.native_relation_sites[CPU_ROWS_SLOT], 1);
            assert!(program.gate_degree() <= 3);
            assert_eq!(program.kernel_hints.full_cubic, full);
        }
        for (origin, sites) in [(true, 1), (false, 4)] {
            let chip = Chip::<_, Val>::new_terminal(ram::Air { origin, ..ram::Air::default() });
            let program = chip.terminal_program();
            assert_eq!(program.native_relation_sites[RAM_LEDGER_SLOT], sites);
            assert_eq!(program.native_relation_sites[..RAM_LEDGER_SLOT], [0; RAM_LEDGER_SLOT]);
        }
        let [jumpdest, dictionary]: [_; 2] =
            numeric::NumericAir::all(numeric::Kind::Jumpdest).try_into().ok().unwrap();
        let jumpdest = Chip::<_, Val>::new_terminal(jumpdest);
        let dictionary = Chip::<_, Val>::new_terminal(dictionary);
        assert_eq!(jumpdest.terminal_program().private_lookup_slots(), 32);
        assert_eq!(dictionary.terminal_program().private_lookup_slots(), 1);
    }
}

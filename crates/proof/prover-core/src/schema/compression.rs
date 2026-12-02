//! Native wide-compression physical layout. Tuple identity and multiplicity
//! are independent of this bounded partition of the committed Main sources.
use ::protocol::chip::StaticChip;
use std::sync::OnceLock;

mod table;

pub const NAMES: [&str; 3] = [
    StaticChip::Blake3CompressHead.name(),
    StaticChip::Blake3CompressTail.name(),
    StaticChip::Blake3CompressRemainder.name(),
];
pub const MAX_LOG_HEIGHT: usize = 20;

#[derive(Clone, Copy, Debug)]
pub struct Layout {
    pub heights: [usize; NAMES.len()],
}

struct Breakpoint {
    first: usize,
    layout: Layout,
    envelope: [usize; NAMES.len()],
    maximal: Vec<[usize; NAMES.len()]>,
}

fn covers(a: [usize; NAMES.len()], b: [usize; NAMES.len()]) -> bool {
    a.into_iter().zip(b).all(|(a, b)| a >= b)
}

fn breakpoints(seal: bool) -> &'static [Breakpoint] {
    static RECURSIVE: OnceLock<Vec<Breakpoint>> = OnceLock::new();
    static SEAL: OnceLock<Vec<Breakpoint>> = OnceLock::new();
    let table = if seal { &SEAL } else { &RECURSIVE };
    table.get_or_init(|| {
        let transitions = if seal { table::SEAL } else { table::RECURSIVE };
        let mut envelope = [0; NAMES.len()];
        let mut maximal = Vec::new();
        transitions
            .iter()
            .map(|&(first, heights)| {
                let layout = Layout { heights };
                for (bound, height) in envelope.iter_mut().zip(layout.heights) {
                    *bound = (*bound).max(height);
                }
                if !maximal.iter().any(|&candidate| covers(candidate, layout.heights)) {
                    maximal.retain(|&candidate| !covers(layout.heights, candidate));
                    maximal.push(layout.heights);
                }
                Breakpoint { first, layout, envelope, maximal: maximal.clone() }
            })
            .collect()
    })
}

fn breakpoint(live: usize, seal: bool) -> &'static Breakpoint {
    let table = breakpoints(seal);
    &table[table.partition_point(|point| point.first <= live) - 1]
}

impl Layout {
    pub fn spans<'a, T: 'a>(
        self,
        tuples: &'a [T],
    ) -> impl Iterator<Item = (&'static str, &'a [T], usize)> + Clone + 'a {
        assert!(tuples.len() <= self.heights.iter().sum());
        let mut remaining = tuples;
        NAMES.into_iter().zip(self.heights).filter(|&(_, height)| height != 0).map(
            move |(name, height)| {
                let (source, rest) = remaining.split_at(remaining.len().min(height));
                remaining = rest;
                (name, source, height)
            },
        )
    }

    pub fn new(live: usize, seal: bool) -> Self {
        if live > 1 << MAX_LOG_HEIGHT {
            return Self { heights: [live.next_power_of_two(), 0, 0] };
        }
        breakpoint(live, seal).layout
    }

    /// Componentwise envelope at every finite shape breakpoint below `upper`.
    /// Tail height is not monotone across the next head power of two.
    pub fn envelope(upper: usize, seal: bool) -> [usize; NAMES.len()] {
        let mut bound = breakpoint(upper, seal).envelope;
        if upper > 1 << MAX_LOG_HEIGHT {
            bound[0] = upper.next_power_of_two();
        }
        bound
    }

    /// Joint layouts for an ambiguous estimate. Every component of a retained
    /// tuple occurs together at a canonical breakpoint.
    pub fn reachable(upper: usize, seal: bool) -> impl Iterator<Item = [usize; NAMES.len()]> {
        breakpoint(upper, seal).maximal.iter().copied()
    }

    pub fn prepare() {
        breakpoints(false);
        breakpoints(true);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frozen_layouts_match_expected_geometry() {
        use crate::protocol::{protocol_config, ConfigClass, SEAL_STACK_LOG_HEIGHT};

        let recursive = protocol_config().stage(ConfigClass::Recursive);
        let terminal = protocol_config().stage(ConfigClass::Seal);
        assert_eq!(SEAL_STACK_LOG_HEIGHT, 20);
        assert_eq!((recursive.log_blowup, recursive.num_queries), (2, 122));
        assert_eq!((terminal.log_blowup, terminal.num_queries), (4, 57));
        let limit = 1usize << MAX_LOG_HEIGHT;
        for seal in [false, true] {
            let mut endpoints = vec![0, limit];
            for h in 0..MAX_LOG_HEIGHT {
                let head = 1 << h;
                endpoints.extend([head, head + 1]);
                for t in 1..h {
                    endpoints.push(head + (1 << t) + 1);
                    if !seal {
                        for r in 1..t {
                            endpoints.push(head + (1 << t) + (1 << r) + 1);
                        }
                    }
                }
            }
            endpoints.sort_unstable();
            endpoints.dedup();
            let mut hash = blake3::Hasher::new();
            let mut bounds = endpoints
                .iter()
                .copied()
                .flat_map(|first| [first.saturating_sub(1), first])
                .collect::<Vec<_>>();
            bounds.extend([limit + 1, 2 * limit, 2 * limit + 1]);
            bounds.sort_unstable();
            bounds.dedup();
            for live in bounds {
                hash.update(&(live as u64).to_le_bytes());
                for value in
                    Layout::new(live, seal).heights.into_iter().chain(Layout::envelope(live, seal))
                {
                    hash.update(&(value as u64).to_le_bytes());
                }
                let reachable = Layout::reachable(live, seal).collect::<Vec<_>>();
                hash.update(&(reachable.len() as u64).to_le_bytes());
                for value in reachable.into_iter().flatten() {
                    hash.update(&(value as u64).to_le_bytes());
                }
            }
            let expected = if seal {
                "0ef47b560e35811d57c1c2d22ec487c0d27cc2e17456a770cb777a9f8f1d318c"
            } else {
                "257c7eed2d3e429808bdfebf242ae269e259e305d825f3cc5c13fce035a3970f"
            };
            assert_eq!(hash.finalize().to_hex().as_str(), expected);
        }
    }
}

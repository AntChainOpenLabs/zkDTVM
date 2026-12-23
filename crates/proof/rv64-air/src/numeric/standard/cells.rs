//! Group only contiguous operands of the same phase. The two possible
//! alignments use separate affine keys and complementary multiplicities.
use super::*;
use crate::precompiles::ram::OperandWord;

pub(in crate::numeric) struct Segment {
    pub(super) first_site: usize,
    pub(super) pointer: usize,
    pub(super) word_count: usize,
    pub(super) write_kind: WriteKind,
}
impl Segment {
    pub(in crate::numeric) fn from_sites(sites: &[Site]) -> Vec<Self> {
        let mut first_site = 0;
        let mut out = vec![];
        for run in sites.chunk_by(|a, b| {
            a.pointer == b.pointer
                && a.write_kind == b.write_kind
                && a.phase == b.phase
                && a.word + 1 == b.word
        }) {
            assert_eq!(run[0].word, 0);
            assert_eq!(run.len() % 2, 0);
            out.push(Self {
                first_site,
                pointer: run[0].pointer,
                word_count: run.len(),
                write_kind: run[0].write_kind,
            });
            first_site += run.len();
        }
        out
    }
    pub(super) fn cell_count(&self, split: bool) -> usize {
        self.word_count / 2 + usize::from(split)
    }
    pub(super) fn cell_operation(&self, i: usize, split: bool) -> WriteKind {
        match self.write_kind {
            WriteKind::FullOverwrite if split && (i == 0 || i == self.word_count / 2) => {
                WriteKind::SubWrite
            }
            op => op,
        }
    }
    pub(super) fn width(&self) -> usize {
        self.word_count + if self.write_kind == WriteKind::FullOverwrite { 8 } else { 4 }
    }
}

pub(super) fn retain_cells<AB: NativeAirBuilder<F = F>>(
    b: &mut AB,
    kind: Kind,
    pointers: &[&Pointer<AB::VarMaybeExt>],
    mut aux: &[AB::VarMaybeExt],
    words: &[OperandWord<AB::VarMaybeExt>],
    step: &[AB::VarMaybeExt; 2],
    active: &AB::VarMaybeExt,
) -> Vec<AB::VarMaybeExt> {
    let segments = &kind.layout().segments;
    let mut weights = Vec::with_capacity(words.len() + segments.len());
    for segment in segments {
        let (local, rest) = aux.split_at(segment.width());
        aux = rest;
        let (carries, edges) = local.split_at(segment.word_count);
        let pointer = pointers[segment.pointer];
        // Each selected address, including cell zero, is authenticated
        // against aligned RAM. Eliminating the low carry gives
        // B_i - B_0 - 8*i + 2^32*c1 = k*p. For i<=32, |k|<8 and
        // 8 divides k*p. Thus k=0 and the low limb fixes c0 uniquely.
        // A disabled final cell has no other consumer. Keep the general
        // fallback if a future operation extends this segment bound.
        for (i, pair) in carries.chunks_exact(2).enumerate() {
            if i >= 32 {
                span::boolean(b, pair[0].clone());
            }
            span::boolean(b, pair[1].clone());
        }
        for high_half in [false, true] {
            let offset = usize::from(high_half);
            let weight = if high_half {
                pointer.high_half.clone()
            } else {
                active.clone() - pointer.high_half.clone()
            };
            for cell in 0..segment.cell_count(high_half) {
                let carry = |j: usize| {
                    if cell == 0 {
                        AB::zero_maybe()
                    } else {
                        carries[2 * (cell - 1) + j].clone()
                    }
                };
                let c0 = carry(0usize);
                let c1 = carry(1usize);
                let address = [
                    pointer.limbs[0].clone() - constant::<AB>(4) * pointer.high_half.clone()
                        + constant::<AB>((8 * cell) as u32)
                        - constant::<AB>(65536) * c0.clone(),
                    pointer.limbs[1].clone() + c0 - constant::<AB>(65536) * c1.clone(),
                    pointer.limbs[2].clone() + c1,
                ];
                let op = segment.cell_operation(cell, high_half);
                let limb = |j: usize, after: bool| {
                    let half = 2 * cell + j / 2;
                    if !after && segment.write_kind == WriteKind::FullOverwrite {
                        return if op == WriteKind::FullOverwrite {
                            AB::zero_maybe()
                        } else {
                            edges[if cell == 0 { j } else { 4 + j }].clone()
                        };
                    }
                    if half < offset {
                        return edges[j].clone();
                    }
                    if half >= segment.word_count + offset {
                        return edges[edges.len() - 4 + j].clone();
                    }
                    let word = &words[segment.first_site + half - offset];
                    if after && op != WriteKind::Read {
                        word.after[j % 2].clone()
                    } else {
                        word.before[j % 2].clone()
                    }
                };
                b.retain_request_lookup(
                    constant::<AB>(Relation::RamEffect as u32),
                    RamEffectTuple {
                        step: step.clone(),
                        site: constant::<AB>((segment.first_site + cell) as u32),
                        address,
                        operation: constant::<AB>(op as u32),
                        before: core::array::from_fn::<_, 4, _>(|j| limb(j, false)),
                        after: core::array::from_fn::<_, 4, _>(|j| limb(j, true)),
                    }
                    .fields(),
                );
                weights.push(weight.clone());
            }
        }
    }
    assert!(aux.is_empty());
    weights
}

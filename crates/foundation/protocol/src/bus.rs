//! Field order shared by the producers and consumers of native request buses.

pub trait BusTuple<T> {
    fn fields(self) -> impl Iterator<Item = T>;
}

pub struct EffectTuple<T, const N: usize = 13> {
    pub step: [T; 2],
    pub payload: [T; N],
}

impl<T, const N: usize> BusTuple<T> for EffectTuple<T, N> {
    fn fields(self) -> impl Iterator<Item = T> {
        self.step.into_iter().chain(self.payload)
    }
}

impl<T> EffectTuple<T> {
    /// Pack an RV64 instruction effect as the opcode, both operands, and the result.
    pub fn rv64(step: [T; 2], opcode: T, lhs: [T; 4], rhs: [T; 4], result: [T; 4]) -> Self {
        let [lhs0, lhs1, lhs2, lhs3] = lhs;
        let [rhs0, rhs1, rhs2, rhs3] = rhs;
        let [res0, res1, res2, res3] = result;
        Self {
            step,
            payload: [
                opcode, lhs0, lhs1, lhs2, lhs3, rhs0, rhs1, rhs2, rhs3, res0, res1, res2, res3,
            ],
        }
    }
}

pub struct RamEffectTuple<T, const A: usize = 3, const W: usize = 4> {
    pub step: [T; 2],
    pub site: T,
    pub address: [T; A],
    pub operation: T,
    pub before: [T; W],
    pub after: [T; W],
}

impl<T, const A: usize, const W: usize> BusTuple<T> for RamEffectTuple<T, A, W> {
    fn fields(self) -> impl Iterator<Item = T> {
        self.step
            .into_iter()
            .chain([self.site])
            .chain(self.address)
            .chain([self.operation])
            .chain(self.before)
            .chain(self.after)
    }
}

pub struct RomFetchTuple<T> {
    pub instruction: [T; 26],
    pub register_selectors: [T; 24],
}

impl<T> BusTuple<T> for RomFetchTuple<T> {
    fn fields(self) -> impl Iterator<Item = T> {
        self.instruction.into_iter().chain(self.register_selectors)
    }
}

pub struct HintFrameTuple<T> {
    pub step: [T; 2],
    pub pointer: [T; 3],
    pub length: [T; 2],
}

impl<T> BusTuple<T> for HintFrameTuple<T> {
    fn fields(self) -> impl Iterator<Item = T> {
        self.step.into_iter().chain(self.pointer).chain(self.length)
    }
}

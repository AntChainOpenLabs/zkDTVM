//! Field order shared by the producers and consumers of RV32 request buses.

pub trait BusTuple<T> {
    fn fields(self) -> impl Iterator<Item = T>;
}

pub struct EffectTuple<T> {
    pub step: [T; 2],
    pub payload: [T; 8],
}

impl<T> BusTuple<T> for EffectTuple<T> {
    fn fields(self) -> impl Iterator<Item = T> {
        self.step.into_iter().chain(self.payload)
    }
}

pub struct RamEffectTuple<T> {
    pub step: [T; 2],
    pub site: T,
    pub address: [T; 2],
    pub operation: T,
    pub before: [T; 2],
    pub after: [T; 2],
}

impl<T> BusTuple<T> for RamEffectTuple<T> {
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
    pub instruction: [T; 22],
    pub register_selectors: [T; 24],
}

impl<T> BusTuple<T> for RomFetchTuple<T> {
    fn fields(self) -> impl Iterator<Item = T> {
        self.instruction.into_iter().chain(self.register_selectors)
    }
}

pub struct HintFrameTuple<T> {
    pub step: [T; 2],
    pub pointer: [T; 2],
    pub length: [T; 2],
}

impl<T> BusTuple<T> for HintFrameTuple<T> {
    fn fields(self) -> impl Iterator<Item = T> {
        self.step.into_iter().chain(self.pointer).chain(self.length)
    }
}

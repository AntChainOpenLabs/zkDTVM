//! Constraint specification
//! Each active row matches one numeric call at its execution step. A memory
//! operand binds the second argument to a distinct aligned source block.
//! Immediate forms omit that source. The shift and division chips constrain
//! the selected result and its RAM effects. Padding sends no call.

use super::{fixed::Call, *};
use abi::syscalls::{DivRemProjection, Shift256};
mod divrem;
mod shift;
mod witness;
pub(super) use witness::new;
include!("shift_div_writer.rs");
#[derive(AlignedBorrow)]
#[repr(C)]
struct Header<T> {
    active: T,
    step: [T; 2],
    dst: BlockAddress<T>,
    src: BlockAddress<T>,
    different: [T; 3],
}

fn distinct<AB: NativeAirBuilder>(
    b: &mut AB,
    a: [AB::VarMaybeExt; 3],
    other: [AB::VarMaybeExt; 3],
    inverse: &[AB::VarMaybeExt; 3],
    enabled: AB::VarMaybeExt,
) {
    b.assert_eq(
        a.into_iter()
            .zip(other)
            .zip(inverse)
            .map(|((x, y), inv)| (x - y) * inv.clone())
            .sum::<AB::VarMaybeExt>(),
        enabled,
    );
}

impl<T: AbstractField> Header<T> {
    fn bind<AB: NativeAirBuilder<VarMaybeExt = T>>(
        &self,
        b: &mut AB,
        code: T,
        imm: T,
        arg: [T; 4],
        memory: T,
    ) {
        span::boolean(b, self.active.clone());
        self.dst.eval(b, self.active.clone());
        self.src.eval(b, memory.clone());
        let dst = self.dst.cell::<AB>(0);
        let src = self.src.cell::<AB>(0);
        distinct(b, dst.clone(), src.clone(), &self.different, memory.clone());
        for (v, ptr) in arg.iter().zip(register::<AB>(src)) {
            b.assert_zero(memory.clone() * (v.clone() - ptr));
        }
        let returned = [code.clone(), imm, AB::zero_maybe(), AB::zero_maybe()];
        b.request_lookup(
            constant::<AB>(Relation::NumericCall as u32),
            EffectTuple::rv64(self.step.clone(), code, register::<AB>(dst), arg, returned).fields(),
            self.active.clone(),
            false,
        );
    }
}

fn packed<AB: NativeAirBuilder>(v: &[AB::VarMaybeExt], i: usize) -> [AB::VarMaybeExt; 4] {
    let bytes: [_; 8] = core::array::from_fn(|j| v[i * 8 + j].clone());
    span::packed::<AB>(&bytes)
}
pub(super) fn width(kind: Kind) -> usize {
    if matches!(kind, Kind::Shift256 | Kind::ShortShift) {
        shift::width(kind)
    } else {
        divrem::width(kind)
    }
}
pub(super) fn build<AB: NativeAirBuilder<F = F>>(b: &mut AB, kind: Kind) {
    if matches!(kind, Kind::Shift256 | Kind::ShortShift) {
        shift::build(b, kind)
    } else {
        divrem::build(b, kind)
    }
}

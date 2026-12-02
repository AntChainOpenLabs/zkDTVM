//! RV32 semantic engine, split by responsibility.

mod capture;
mod fast;
pub(crate) mod window;

pub use capture::{CapturePolicy, SnapshotCapture, WitnessCapture};
pub(crate) use fast::PlainRuntime;
pub use window::{
    CallHeader, HintImportObservation, PortableRam, WindowCall, WindowEdge, WindowGuest,
    WindowMemory,
};

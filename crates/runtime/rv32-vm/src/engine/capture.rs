/// Determines whether the window executor retains precompile witness words.
pub trait CapturePolicy: Send {
    const WITNESS: bool;
}

pub struct SnapshotCapture;

impl CapturePolicy for SnapshotCapture {
    const WITNESS: bool = false;
}

pub struct WitnessCapture;

impl CapturePolicy for WitnessCapture {
    const WITNESS: bool = true;
}

pub(crate) mod arithmetic;
mod ec_events;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) use ec_events::affine_256;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) mod fp381;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) mod fptower;

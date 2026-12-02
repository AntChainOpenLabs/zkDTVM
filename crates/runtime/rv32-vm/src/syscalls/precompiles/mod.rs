mod ec_events;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) use ec_events::affine_256;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) mod fp381;
pub mod fptower;
pub mod keccak256;
pub mod sha256;
pub mod u256x2048_mul;
pub mod uint256;
pub mod weierstrass;

pub(crate) use ec_events::{ec_add, ec_double};

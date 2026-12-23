//! Window capture shared by portable execution and native translation.

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod native;
pub mod rv64;
mod shared;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub use native::cache_dir;
pub use shared::WindowWords;

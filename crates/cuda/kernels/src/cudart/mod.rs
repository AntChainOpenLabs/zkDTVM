#[allow(non_camel_case_types)]
#[allow(non_snake_case)]
#[allow(non_upper_case_globals)]
pub mod binding {
    include!(concat!(env!("OUT_DIR"), "/cuda_bindings.rs"));
}

pub mod allocation;
pub mod error;
pub mod hardware;
pub mod memory_pool;
pub mod resource;
pub mod stream;

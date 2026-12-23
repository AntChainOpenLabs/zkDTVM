use crate::{read_vec_raw, syscall_hint_oracle, syscall_public_write, OracleId, ReadVecResult};
#[cfg(feature = "codec")]
use serde::{de::DeserializeOwned, Serialize};

#[cfg(feature = "codec")]
struct PublicWriter;

#[cfg(feature = "codec")]
impl std::io::Write for PublicWriter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        commit_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Read one input frame into an owned buffer. An empty frame returns an empty
/// vector. Reading past the last frame panics.
///
/// The bump allocator rounds the capacity up to a multiple of eight bytes.
/// With `embedded`, the capacity equals the frame length.
///
/// ### Examples
/// ```ignore
/// let data: Vec<u8> = zkdtvm_guest::io::read_vec();
/// ```
#[track_caller]
pub fn read_vec() -> Vec<u8> {
    let ReadVecResult { ptr, len, capacity } = read_vec_raw();

    if ptr.is_null() {
        panic!(
            "Tried to read from the input stream, but it was empty @ {} \n
            Was the expected input frame supplied?",
            std::panic::Location::caller()
        )
    }
    // SAFETY: read_vec_raw transfers the buffer and its exact Vec layout, including empty frames.
    unsafe { Vec::from_raw_parts(ptr, len, capacity) }
}

/// Borrow one complete input frame directly from guest input storage.
///
/// The frame remains valid for the rest of guest execution. Panics at EOF.
#[track_caller]
pub fn read_slice() -> &'static [u8] {
    #[cfg(target_os = "zkvm")]
    {
        let (ptr, len, _) = crate::read_fresh_frame_raw().expect("expected an input frame");
        // SAFETY: The initialized frame is never reused or handed out as mutable storage.
        unsafe { core::slice::from_raw_parts(ptr, len) }
    }
    #[cfg(not(target_os = "zkvm"))]
    unreachable!("read_slice should only be called on the zkvm target")
}

/// Decode one complete bincode input chunk as T; panics at EOF or invalid encoding.
///
/// ### Examples
/// ```ignore
/// use serde::{Deserialize, Serialize};
///
/// #[derive(Serialize, Deserialize)]
/// struct MyStruct {
///     a: u32,
///     b: u32,
/// }
///
/// let data: MyStruct = zkdtvm_guest::io::read();
/// ```
#[cfg(feature = "codec")]
#[track_caller]
pub fn read<T: DeserializeOwned>() -> T {
    bincode::deserialize(read_slice()).expect("deserialization failed")
}

/// Append the bincode encoding of a value to the public byte stream; panics on serialization
/// failure.
///
/// ### Examples
/// ```ignore
/// use serde::{Deserialize, Serialize};
///
/// #[derive(Serialize, Deserialize)]
/// struct MyStruct {
///     a: u32,
///     b: u32,
/// }
///
/// let data = MyStruct {
///     a: 1,
///     b: 2,
/// };
/// zkdtvm_guest::io::commit(&data);
/// ```
#[cfg(feature = "codec")]
pub fn commit<T: Serialize>(value: &T) {
    let writer = PublicWriter;
    bincode::serialize_into(writer, value).expect("serialization failed");
}

/// Append bytes to the public values stream; an empty slice adds no bytes.
///
/// ### Examples
/// ```ignore
/// let data = vec![1, 2, 3, 4];
/// zkdtvm_guest::io::commit_slice(&data);
/// ```
pub fn commit_slice(buf: &[u8]) {
    if !buf.is_empty() {
        unsafe { syscall_public_write(buf.as_ptr(), buf.len()) };
    }
}

/// Request the reply frames for one of the supported host computations.
pub fn hint_oracle(id: OracleId, payload: &[u8]) {
    let len = u16::try_from(payload.len()).expect("oracle payload exceeds the guest ABI");
    unsafe { syscall_hint_oracle(id.pack_arg0(len), payload.as_ptr()) };
}

use enum_map::Enum;
use serde::{Deserialize, Serialize};
use strum::EnumIter;

/// Defines the host enum from the ABI-owned syscall table.
macro_rules! define_syscall_code {
    ($default_name:ident = $default_value:expr; $($name:ident = $value:expr;)*) => {
        /// Registered system calls encoded as `id | table << 8`.
        #[derive(
            Debug,
            Copy,
            Clone,
            PartialEq,
            Eq,
            Hash,
            EnumIter,
            Ord,
            PartialOrd,
            Serialize,
            Deserialize,
            Enum,
            Default,
        )]
        #[allow(non_camel_case_types)]
        #[allow(clippy::upper_case_acronyms)]
        #[repr(u32)]
        pub enum SyscallCode {
            #[default]
            $default_name = $default_value,
            $($name = $value,)*
        }

        impl SyscallCode {
            /// Decode the full guest x5, rejecting unregistered bases or invalid upper bits.
            #[must_use]
            pub fn decode(raw: u64) -> Option<(Self, u16)> {
                let (base, immediate) = abi::syscalls::decode_syscall(raw)?;
                let code = match base {
                    $default_value => Self::$default_name,
                    $($value => Self::$name,)*
                    _ => return None,
                };
                Some((code, immediate))
            }

            /// Decode the base of a 32-bit encoded selector.
            #[must_use]
            pub fn try_from_u32(value: u32) -> Option<Self> {
                Self::decode(value.into()).map(|(code, _)| code)
            }

            /// Create a [`SyscallCode`] from its ABI number.
            #[must_use]
            pub fn from_u32(value: u32) -> Self {
                Self::try_from_u32(value)
                    .unwrap_or_else(|| panic!("invalid syscall number: {value}"))
            }
        }
    };
}

abi::for_each_syscall!(define_syscall_code);

impl SyscallCode {
    /// Get the system call identifier.
    #[must_use]
    pub fn syscall_id(self) -> u32 {
        (self as u32).to_le_bytes()[0].into()
    }
}

impl core::fmt::Display for SyscallCode {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{self:?}")
    }
}

#[cfg(test)]
mod tests {
    use super::SyscallCode;
    use strum::IntoEnumIterator;

    #[test]
    fn host_enum_is_generated_from_the_abi_table() {
        let host: Vec<_> =
            SyscallCode::iter().map(|code| (format!("{code:?}"), code as u32)).collect();
        let abi: Vec<_> = abi::syscalls::SYSCALL_TABLE
            .iter()
            .map(|(name, code)| (name.to_string(), *code))
            .collect();
        assert_eq!(host, abi);
    }

    #[test]
    fn decodes_encoded_host_values() {
        for code in SyscallCode::iter() {
            assert_eq!(SyscallCode::try_from_u32(code as u32), Some(code));
        }
        assert_eq!(SyscallCode::try_from_u32(u32::MAX), None);
    }

    #[test]
    fn full_selector_matches_numeric_or_input_abi() {
        for code in SyscallCode::iter() {
            let base = u64::from(code as u32);
            assert_eq!(SyscallCode::decode(base), Some((code, 0)));
            assert_eq!(SyscallCode::decode(base | (1 << 32)), None);
            let immediate = u16::MAX;
            let accepts_immediate = matches!(
                code,
                SyscallCode::KECCAK256_SHORT
                    | SyscallCode::KECCAK256_FINAL
                    | SyscallCode::MEMCPY_STREAM_IMM
            );
            let expected = accepts_immediate.then_some((code, immediate));
            assert_eq!(SyscallCode::decode(base | (u64::from(immediate) << 16)), expected);
        }
    }
}

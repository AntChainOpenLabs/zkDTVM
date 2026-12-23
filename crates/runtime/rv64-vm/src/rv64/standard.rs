use super::*;
use crate::syscalls::precompiles::arithmetic;

impl<M: Memory + ?Sized, const CAPTURE: bool> Access<'_, M, CAPTURE> {
    pub(super) fn standard(
        &mut self,
        code: SyscallCode,
        registers: &[u64; 32],
        outputs: &mut Vec<u32>,
    ) -> Result<(), RunError> {
        use SyscallCode::*;
        let (a, b) = (registers[10], registers[11]);
        let invalid = || RunError::InvalidSyscallUsage(code as u64);
        if (a | b) & 3 != 0 {
            return Err(invalid());
        }
        if code == U256XU2048_MUL {
            let (low, high) = (registers[12], registers[13]);
            if (low | high) & 3 != 0 {
                return Err(invalid());
            }
            let mut x = [0; 32];
            let mut y = [0; 256];
            self.read(a, &mut x)?;
            self.read(b, &mut y)?;
            // The two output spans can alias. Validate both before publishing either half.
            check(low, 256)?;
            check(high, 32)?;
            let mut product = [0u64; 36];
            for (i, left) in x.chunks_exact(8).enumerate() {
                let left = u128::from(u64::from_le_bytes(left.try_into().unwrap()));
                let mut carry = 0;
                for (out, right) in product[i..].iter_mut().zip(y.chunks_exact(8)) {
                    let right = u64::from_le_bytes(right.try_into().unwrap());
                    let sum = left * u128::from(right) + u128::from(*out) + carry;
                    *out = sum as u64;
                    carry = sum >> 64;
                }
                product[i + 32] = carry as u64;
            }
            let bytes = product.map(u64::to_le_bytes);
            if CAPTURE {
                self.storage.reserve(outputs, 2 * product.len())?;
                outputs.extend(
                    product.into_iter().flat_map(|word| [word as u32, (word >> 32) as u32]),
                );
            }
            self.write(low, &bytes.as_flattened()[..256])?;
            return self.write(high, &bytes.as_flattened()[256..]);
        }
        let (lhs, rhs) = layout(code).ok_or_else(invalid)?;
        if rhs == 0 && b != 0 {
            return Err(invalid());
        }
        // Snapshot both inputs before writing. Guest spans can overlap, even
        // when they start in different halves of the same RAM cell.
        let mut x = [0u32; 64];
        let mut y = [0u32; 24];
        self.read_words(a, &mut x[..lhs])?;
        self.read_words(b, &mut y[..rhs])?;
        let (output, words): (_, &[u32]) = match code {
            SHA_EXTEND => {
                for i in 16..64 {
                    x[i] =
                        protocol::sha256::schedule_word(x[i - 15], x[i - 2], x[i - 16], x[i - 7]);
                }
                (a + 64, &x[16..])
            }
            SHA_COMPRESS => {
                let mut state: [u32; 8] = y[..8].try_into().unwrap();
                for (word, k) in x.into_iter().zip(protocol::sha256::SHA_COMPRESS_K) {
                    protocol::sha256::compression_round(&mut state, word, k);
                }
                for (dst, word) in y.iter_mut().zip(state) {
                    *dst = dst.wrapping_add(word);
                }
                (b, &y[..8])
            }
            _ => {
                arithmetic::evaluate(code, &mut x[..lhs], &y[..rhs])?;
                (a, &x[..lhs])
            }
        };
        if CAPTURE && code != UINT256_MUL_LO {
            self.storage.reserve(outputs, words.len())?;
            outputs.extend_from_slice(words);
        }
        let mut bytes = [0; 192];
        for (chunk, word) in bytes.chunks_exact_mut(4).zip(words) {
            chunk.copy_from_slice(&word.to_le_bytes());
        }
        if code == SHA_EXTEND {
            self.write_span::<4>(output, &bytes)
        } else {
            self.write(output, &bytes[..words.len() * 4])
        }
    }

    fn read_words(&mut self, address: u64, words: &mut [u32]) -> Result<(), RunError> {
        let mut bytes = [0; 256];
        let input = &mut bytes[..4 * words.len()];
        self.read(address, input)?;
        for (word, chunk) in words.iter_mut().zip(input.chunks_exact(4)) {
            *word = u32::from_le_bytes(chunk.try_into().unwrap());
        }
        Ok(())
    }
}

pub(super) fn layout(code: SyscallCode) -> Option<(usize, usize)> {
    use SyscallCode::*;
    Some(match code {
        SHA_EXTEND => (16, 0),
        SHA_COMPRESS => (64, 8),
        UINT256_MUL => (8, 16),
        UINT256_MUL_LO | BN254_FP_ADD | BN254_FP_SUB | BN254_FP_MUL => (8, 8),
        BN254_FP2_ADD | BN254_FP2_SUB | BN254_FP2_MUL | SECP256K1_ADD | SECP256R1_ADD
        | BN254_ADD => (16, 16),
        SECP256K1_DOUBLE | SECP256R1_DOUBLE | BN254_DOUBLE => (16, 0),
        BLS12381_ADD | BLS12381_FP2_ADD | BLS12381_FP2_SUB | BLS12381_FP2_MUL => (24, 24),
        BLS12381_DOUBLE => (24, 0),
        BLS12381_FP_ADD | BLS12381_FP_SUB | BLS12381_FP_MUL => (12, 12),
        _ => return None,
    })
}

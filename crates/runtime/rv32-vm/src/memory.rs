use rv32::semantics::is_valid_word_address;

use crate::{Opcode, RunError};

#[inline]
pub(crate) fn validate_word_address(addr: u32) {
    assert!(is_valid_word_address(addr), "invalid word address: {addr}");
}

/// Validate a fixed precompile buffer before accessing any of its words.
/// The last word's start, not its byte end, must fit the native address range.
#[inline]
pub(crate) fn check_word_span(base: u32, num_words: usize) -> Result<(), RunError> {
    let last = num_words
        .checked_sub(1)
        .and_then(|n| n.checked_mul(4))
        .and_then(|offset| u32::try_from(offset).ok())
        .and_then(|offset| base.checked_add(offset));
    if is_valid_word_address(base) && last.is_some_and(is_valid_word_address) {
        Ok(())
    } else {
        Err(RunError::InvalidMemoryAccess(Opcode::ECALL, base))
    }
}

/// Check a byte range without excluding bytes in the last legal architectural word.
pub(crate) fn check_byte_span(base: u32, len: u32) -> Result<(), RunError> {
    if len == 0 {
        return Ok(());
    }
    let last = base.checked_add(len - 1);
    if is_valid_word_address(base & !3) && last.is_some_and(|last| is_valid_word_address(last & !3))
    {
        Ok(())
    } else {
        Err(RunError::InvalidMemoryAccess(Opcode::ECALL, base))
    }
}

const LOG_PAGE_LEN: usize = 14;
const PAGE_LEN: usize = 1 << LOG_PAGE_LEN;
// The validator accepts aligned byte addresses strictly below the field prime.
const MAX_PAGE_COUNT: usize = ((abi::consts::KOALABEAR_PRIME - 1) as usize / 4) / PAGE_LEN + 1;
const NO_PAGE: u16 = u16::MAX;
const PAGE_MASK: usize = PAGE_LEN - 1;

#[derive(Debug, Clone)]
pub struct NewPage<V>(Vec<Option<V>>);

impl<V: Copy> NewPage<V> {
    pub fn new() -> Self {
        Self(vec![None; PAGE_LEN])
    }
}

/// Paged memory. Balances both memory locality and total memory usage.
#[derive(Debug, Clone)]
pub struct PagedMemory<V: Copy> {
    /// The internal page table.
    pub page_table: Vec<NewPage<V>>,
    pub index: Vec<u16>,
}

impl<V: Copy> PagedMemory<V> {
    /// The number of lower bits to ignore, since addresses (except registers) are a multiple of 4.
    const NUM_IGNORED_LOWER_BITS: usize = 2;

    /// Get a reference to the memory value at the given address, if it exists.
    pub fn get(&self, addr: u32) -> Option<&V> {
        let (upper, lower) = Self::indices(addr);
        let index = self.index[upper];
        if index == NO_PAGE {
            None
        } else {
            self.page_table[index as usize].0[lower].as_ref()
        }
    }

    /// Insert a value at the given address. Returns the previous value, if any.
    pub fn insert(&mut self, addr: u32, value: V) -> Option<V> {
        self.slot(addr).replace(value)
    }

    fn slot(&mut self, addr: u32) -> &mut Option<V> {
        let (upper, lower) = Self::indices(addr);
        let mut index = self.index[upper];
        if index == NO_PAGE {
            index = self.page_table.len() as u16;
            self.index[upper] = index;
            self.page_table.push(NewPage::new());
        }
        &mut self.page_table[index as usize].0[lower]
    }

    /// Returns an iterator over the occupied addresses.
    pub fn keys(&self) -> impl Iterator<Item = u32> + '_ {
        self.index.iter().enumerate().filter(|(_, &i)| i != NO_PAGE).flat_map(|(i, index)| {
            let upper = i << LOG_PAGE_LEN;
            self.page_table[*index as usize]
                .0
                .iter()
                .enumerate()
                .filter_map(move |(lower, v)| v.map(|_| Self::decompress_addr(upper + lower)))
        })
    }

    /// Break apart an address into an upper and lower index.
    #[inline]
    const fn indices(addr: u32) -> (usize, usize) {
        let index = Self::compress_addr(addr);
        (index >> LOG_PAGE_LEN, index & PAGE_MASK)
    }

    /// Compress an address from the sparse address space to a contiguous space.
    #[inline]
    const fn compress_addr(addr: u32) -> usize {
        addr as usize >> Self::NUM_IGNORED_LOWER_BITS
    }

    /// Decompress an address from a contiguous space to the sparse address space.
    #[inline]
    const fn decompress_addr(addr: usize) -> u32 {
        (addr << Self::NUM_IGNORED_LOWER_BITS) as u32
    }
}

impl<V: Copy> Default for PagedMemory<V> {
    fn default() -> Self {
        Self { page_table: Vec::new(), index: vec![NO_PAGE; MAX_PAGE_COUNT] }
    }
}

#[cfg(test)]
mod high_address_tests {
    use super::PagedMemory;

    #[test]
    fn legal_high_addresses_cross_page_boundaries() {
        let mut memory = PagedMemory::<u32>::default();
        let addresses =
            [0x77ff_fffc, 0x7800_0000, 0x7dff_fffc, 0x7e00_0000, 0x7eff_fffc, 0x7f00_0000];
        for (value, address) in addresses.into_iter().enumerate() {
            assert_eq!(memory.insert(address, value as u32), None);
        }
        for (value, address) in addresses.into_iter().enumerate() {
            assert_eq!(memory.get(address), Some(&(value as u32)));
            assert_eq!(memory.insert(address, u32::MAX), Some(value as u32));
        }
    }
}

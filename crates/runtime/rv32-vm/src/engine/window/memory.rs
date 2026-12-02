use std::collections::HashMap;

use super::WindowMemory;
use crate::{syscalls::SyscallCode, Image, MemoryImage, RunError};

#[derive(Default)]
struct Word {
    value: u32,
    initialized: bool,
    imported: bool,
}

pub struct PortableRam<'a> {
    image: &'a MemoryImage,
    words: HashMap<u32, Word>,
}

impl<'a> PortableRam<'a> {
    pub fn new(image: &'a Image) -> Self {
        Self { image: &image.memory_image, words: HashMap::new() }
    }
}

impl WindowMemory for PortableRam<'_> {
    fn word(&self, address: u32) -> u32 {
        self.words
            .get(&address)
            .map(|word| word.value)
            .or_else(|| self.image.get(&address).copied())
            .unwrap_or_default()
    }

    fn set_word(&mut self, address: u32, value: u32) {
        self.words.entry(address).or_default().value = value;
    }

    fn touch(&mut self, address: u32) {
        if !self.image.contains_key(&address) {
            self.words.entry(address).or_default().initialized = true;
        }
    }

    fn with_words<R>(&self, address: u32, len: usize, read: impl FnOnce(&[u32]) -> R) -> R {
        let words = (0..len).map(|i| self.word(address + 4 * i as u32)).collect::<Vec<_>>();
        read(&words)
    }

    fn set_words(&mut self, address: u32, values: &[u32]) {
        for (i, &value) in values.iter().enumerate() {
            self.set_word(address + 4 * i as u32, value);
        }
    }

    fn touch_words(&mut self, address: u32, len: usize) {
        for i in 0..len {
            self.touch(address + 4 * i as u32);
        }
    }

    fn check_hint_destination(&self, address: u32, len: u32) -> Result<(), RunError> {
        if len == 0 {
            return Ok(());
        }
        for offset in (0..len).step_by(4) {
            let word = address + offset;
            if self.image.contains_key(&word)
                || self.words.get(&word).is_some_and(|word| word.initialized || word.imported)
            {
                return Err(RunError::InvalidSyscallUsage(u64::from(
                    SyscallCode::HINT_READ.syscall_id(),
                )));
            }
        }
        Ok(())
    }

    fn import_frame(&mut self, address: u32, frame: &[u8]) {
        for (i, chunk) in frame.chunks(4).enumerate() {
            let mut bytes = [0; 4];
            bytes[..chunk.len()].copy_from_slice(chunk);
            self.words.insert(
                address + 4 * i as u32,
                Word { value: u32::from_le_bytes(bytes), imported: true, initialized: false },
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_partly_overlapping_frame_is_rejected_before_writing() {
        let mut image = Image::new(Vec::new(), 4, 4);
        image.memory_image.insert(0x1000, 0x1234_5678);
        let mut memory = PortableRam::new(&image);
        assert!(memory.check_hint_destination(0x0ffc, 5).is_err());
        assert_eq!(memory.word(0x0ffc), 0);
        assert_eq!(memory.word(0x1000), 0x1234_5678);
        memory.check_hint_destination(0x1004, 1).unwrap();
        memory.import_frame(0x1004, &[5]);
        assert_eq!(memory.word(0x1004), 5);
    }
}

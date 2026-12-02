use serde::{Deserialize, Serialize};

/// Initial ELF memory. Each segment stores the file-backed words and the size of its mapped tail.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MemoryImage {
    segments: Vec<MemorySegment>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MemorySegment {
    pub start: u32,
    pub file_words: Vec<u32>,
    pub word_count: u32,
}

impl MemoryImage {
    pub(crate) fn new(segments: Vec<MemorySegment>) -> Self {
        Self { segments }
    }

    pub fn len(&self) -> usize {
        self.segments.iter().map(|segment| segment.word_count as usize).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.segments.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.segments.iter().flat_map(|segment| {
            (0..segment.word_count).map(|index| {
                let word = segment.file_words.get(index as usize).copied().unwrap_or(0);
                (segment.start + 4 * index, word)
            })
        })
    }

    /// An address in a mapped zero-fill tail has a value of zero.
    pub fn get(&self, address: &u32) -> Option<&u32> {
        let at = self.segments.partition_point(|segment| segment.start <= *address);
        let segment = self.segments.get(at.checked_sub(1)?)?;
        let delta = *address - segment.start;
        let index = delta / 4;
        (delta.is_multiple_of(4) && index < segment.word_count)
            .then(|| segment.file_words.get(index as usize).unwrap_or(&0))
    }

    pub fn contains_key(&self, address: &u32) -> bool {
        self.get(address).is_some()
    }

    /// Supply a word in a synthetic execution fixture.
    #[doc(hidden)]
    pub fn insert(&mut self, address: u32, word: u32) {
        assert_eq!(address % 4, 0);
        let at = self.segments.partition_point(|segment| segment.start <= address);
        if let Some(segment) = at.checked_sub(1).map(|i| &mut self.segments[i]) {
            let index = (address - segment.start) as usize / 4;
            if index < segment.word_count as usize {
                if index >= segment.file_words.len() {
                    segment.file_words.resize(index + 1, 0);
                }
                segment.file_words[index] = word;
                return;
            }
        }
        self.segments
            .insert(at, MemorySegment { start: address, file_words: vec![word], word_count: 1 });
    }
}

impl core::ops::Index<&u32> for MemoryImage {
    type Output = u32;

    fn index(&self, address: &u32) -> &Self::Output {
        self.get(address).expect("address in memory image")
    }
}

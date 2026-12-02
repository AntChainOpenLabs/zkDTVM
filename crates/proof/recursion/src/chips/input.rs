//! Native Input witnesses for chronological calls, queue operations and BLAKE.
use crate::{
    chips::transcript::blake3::{BlakeAir, BlakeRecord, BLAKE_BUSES},
    seal::config::F,
};
use ::protocol::chip::{ChipIdentity, HartChip};
use blake3_air::blake3::stream::{visit_message, Event};
use p3_air::BaseAir;
use p3_matrix::Matrix;
use prover_core::{
    engine::trace::CompressedMatrix,
    ir::air::{AirSchema, NativeAir, NativeAirBuilder},
    protocol::blake3::Purpose,
    schema::input::CallState,
};
use rv32::byte::ByteCounts;
use rv32_air::{
    input::{
        self as input, Call, CallsAir, Frame, FrameAir, InputWord, Prefix, PrefixAir, QueueBuses,
        WordsAir,
    },
    SourceProfile,
};

fn buses() -> QueueBuses {
    QueueBuses { kind: BLAKE_BUSES.xor.kind, compression: BLAKE_BUSES.compression }
}
pub struct InputRecord {
    pub calls: CompressedMatrix<F>,
    pub prefixes: CompressedMatrix<F>,
    pub frames: CompressedMatrix<F>,
    pub words: CompressedMatrix<F>,
    pub public: Vec<F>,
    bytes: [ByteCounts; 5],
    compression: CompressedMatrix<F>,
}
impl InputRecord {
    pub fn into_traces(self) -> (Vec<(String, CompressedMatrix<F>)>, [ByteCounts; 5]) {
        let mut traces = vec![(InputAir::Compression.name(), self.compression)];
        traces.push(("InputCalls".into(), self.calls));
        for (name, matrix) in [
            ("InputPrefix", self.prefixes),
            ("InputFrame", self.frames),
            (input::WORDS_NAME, self.words),
        ] {
            if matrix.main.height() != 0 {
                traces.push((name.into(), matrix));
            }
        }
        (traces, self.bytes)
    }
    pub fn new(
        calls: &[Call],
        prefixes: &[Prefix],
        frames: &[Frame],
        words: &[InputWord],
        before: CallState,
    ) -> Result<(Self, CallState), &'static str> {
        let [mut call_bytes, mut prefix_bytes, mut frame_bytes, mut word_bytes] =
            core::array::from_fn(|_| ByteCounts::default());
        let call_trace = CallsAir { buses: buses() }.trace(calls, before, &mut call_bytes)?;
        let (prefixes, prefix_hashes) =
            PrefixAir { buses: buses() }.trace(prefixes, &mut prefix_bytes)?;
        let frames = FrameAir.trace(frames, &mut frame_bytes)?;
        let words = WordsAir.trace(words, &mut word_bytes)?;
        if call_trace.hashes.len() + prefix_hashes.len() > 1 << input::LOG_CAPACITY {
            return Err("Input queue hash capacity");
        }
        let mut hashes = BlakeRecord::default();
        for job in call_trace.hashes.into_iter().chain(prefix_hashes) {
            visit_message(Purpose::HintQueue, &job.message(), |event| {
                let Event::Data { input, .. } = event else {
                    unreachable!("fixed single-block hint queue message");
                };
                hashes.record_compression(Purpose::HintQueue, true, input);
            });
        }
        let (compression, compression_bytes) = hashes.queue_compression();
        Ok((
            Self {
                calls: call_trace.rows,
                prefixes,
                frames,
                words,
                public: call_trace.public,
                bytes: [call_bytes, prefix_bytes, frame_bytes, word_bytes, compression_bytes],
                compression,
            },
            call_trace.after,
        ))
    }
}
#[derive(Clone, Copy)]
pub enum InputAir {
    Calls(CallsAir),
    Prefix(PrefixAir),
    Frame(FrameAir),
    Words(WordsAir),
    Compression,
}
impl InputAir {
    pub fn for_profile(profile: prover_core::schema::manifest::profile::Profile) -> Self {
        match profile.input().expect("Input chip profile") {
            0 => Self::Calls(CallsAir { buses: buses() }),
            1 => Self::Prefix(PrefixAir { buses: buses() }),
            2 => Self::Frame(FrameAir),
            3 => Self::Words(WordsAir),
            4 => Self::Compression,
            _ => unreachable!("native Input profile"),
        }
    }
    pub fn public_width(&self) -> usize {
        // The last three words bind the private budget prefix, group end
        // (only Calls owns it), and the group identifier in the Main manifest.
        if matches!(self, Self::Calls(_)) {
            input::PUBLIC_WIDTH + 3
        } else {
            3
        }
    }
    pub fn required_in_group(&self) -> bool {
        !matches!(self, Self::Prefix(_) | Self::Frame(_) | Self::Words(_))
    }
    pub fn source_profile(&self) -> SourceProfile {
        let maximum_height = if matches!(self, Self::Words(_)) {
            input::WORDS_LOG_CAPACITY
        } else {
            input::LOG_CAPACITY
        };
        SourceProfile { mandatory: true, maximum_height, exact_height: None }
    }
}
macro_rules! dispatch {
    ($s:expr,$a:ident=>$e:expr) => {
        match $s {
            InputAir::Calls($a) => $e,
            InputAir::Prefix($a) => $e,
            InputAir::Frame($a) => $e,
            InputAir::Words($a) => $e,
            InputAir::Compression => {
                let $a = &BlakeAir::Compression;
                $e
            }
        }
    };
}
impl BaseAir<F> for InputAir {
    fn width(&self) -> usize {
        dispatch!(self,a=>BaseAir::<F>::width(a))
    }
}
impl<AB: NativeAirBuilder<F = F>> NativeAir<AB> for InputAir {
    fn width(&self) -> usize {
        dispatch!(self,a=>NativeAir::<AB>::width(a))
    }
    fn num_public_values(&self) -> usize {
        self.public_width()
    }
    fn required_max_beta_power(&self) -> usize {
        dispatch!(self,a=>NativeAir::<AB>::required_max_beta_power(a))
    }
    fn build(&self, b: &mut AB) {
        dispatch!(self,a=>a.build(b))
    }
}
impl AirSchema<F> for InputAir {
    fn native_lookup_keys(&self) -> bool {
        true
    }

    fn allows_weighted_member_send(&self) -> bool {
        matches!(self, Self::Compression)
    }

    fn identity(&self) -> ChipIdentity {
        match self {
            Self::Calls(_) => ChipIdentity::Hart(HartChip::InputCalls),
            Self::Prefix(_) => ChipIdentity::Hart(HartChip::InputPrefix),
            Self::Frame(_) => ChipIdentity::Hart(HartChip::InputFrame),
            Self::Words(_) => ChipIdentity::Hart(HartChip::InputWords),
            Self::Compression => ChipIdentity::Hart(HartChip::InputBlake3Compression),
        }
    }
    fn max_trace_log_height(&self) -> usize {
        self.source_profile().maximum_height
    }
}

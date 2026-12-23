//! Recovery from lost frames (D9, D283). Each P frame predicts from the frame before it, so one the
//! viewer loses makes every later one useless to it. The application says which frames are lost
//! ([`crate::session::Session::invalidate`]), and the next frame predicts from an older one that
//! the viewer has, where it would otherwise have to be a key frame.
//!
//! Every [`INTERVAL`]th frame and every key frame is kept for that, for a while (`life`). The
//! decoder stores it in a reference slot of its own, beside LAST's, and the session copies what the
//! next frame reads of it ([`Kept`]): its source, its reconstruction, its blocks and the static map
//! after it. The newer the frame, the better it predicts, so most are kept for a short while; but
//! even one from half a second before predicts far better than nothing, so some stay for longer.
//! [`Chain`] follows which frames the last one rests on, and [`Sent`] which went out as they were
//! coded, so that the decoder has them.
//!
//! A recovery frame starts from the kept copy, put back in the place of the frame before. It is
//! error resilient: it predicts neither its vectors nor its segment ids from the frame before,
//! whose blocks the decoder may lack, and it starts from the default loop filter adjustments and
//! probabilities, as every frame does anyway.

use std::sync::atomic::{AtomicU64, Ordering};

use vp9e_core::header::Profile;
use vp9e_gpu::{Error, Gpu, GpuBuffer, Memory};

use crate::frame::FrameOutput;
use crate::source::GpuPicture;
use crate::statics::StaticMap;

/// How many frames are kept at once, in the decoder's slots from 1 on: all it has but LAST's.
pub const KEPT: usize = 7;

/// How many frames apart they are.
pub const INTERVAL: u64 = 4;

/// For how many frames the frame `ticket` is kept: every fourth of the frames kept for four times
/// as long, so that together they fill the [`KEPT`] places.
const fn life(ticket: u64) -> u64 {
    let long = 4 * INTERVAL;
    if ticket.is_multiple_of(long) {
        4 * long
    } else {
        long
    }
}

/// What the frame after a frame reads of it, copied.
#[derive(Debug)]
pub struct Kept<B> {
    source: GpuPicture<B>,
    recon: GpuPicture<B>,
    grid: B,
    mvs: B,
    ages: B,
    last_q: B,
    history: B,
}

impl<B: GpuBuffer> Kept<B> {
    /// Room for a frame of `width` by `height` in `profile`.
    pub fn new<G: Gpu<Buffer = B>>(
        gpu: &G,
        width: usize,
        height: usize,
        profile: Profile,
    ) -> Result<Self, Error> {
        let cells = 4 * width.div_ceil(8) * height.div_ceil(8);
        let superblocks = 4 * width.div_ceil(64) * height.div_ceil(64);
        Ok(Self {
            source: GpuPicture::new(gpu, width, height, profile)?,
            recon: GpuPicture::new(gpu, width, height, profile)?,
            grid: gpu.alloc(cells, Memory::Device)?,
            mvs: gpu.alloc(cells, Memory::Device)?,
            ages: gpu.alloc(superblocks, Memory::Device)?,
            last_q: gpu.alloc(superblocks, Memory::Device)?,
            history: gpu.alloc(superblocks, Memory::Device)?,
        })
    }

    /// The buffers of a frame, its `source`, its coded blocks `out` and the static map after it,
    /// each with its copy here. The rest of the map follows the session's frames, not the
    /// decoder's: the refresh's scan and scene detection's average.
    fn pairs<'a>(
        &'a self,
        source: &'a GpuPicture<B>,
        out: &'a FrameOutput<B>,
        statics: &'a StaticMap<B>,
    ) -> impl Iterator<Item = (&'a B, &'a B)> {
        let sources = source.planes.iter().zip(&self.source.planes);
        let recons = out.recon.planes.iter().zip(&self.recon.planes);
        sources.chain(recons).chain([
            (&out.grid, &self.grid),
            (&out.mvs, &self.mvs),
            (&statics.ages, &self.ages),
            (&statics.last_q, &self.last_q),
            (&statics.history, &self.history),
        ])
    }

    /// Records the copy of the last frame: its `source`, its coded blocks `out` and the static map
    /// after it.
    pub fn keep<G: Gpu<Buffer = B>>(
        &self,
        gpu: &G,
        batch: &mut G::Batch,
        source: &GpuPicture<B>,
        out: &FrameOutput<B>,
        statics: &StaticMap<B>,
    ) -> Result<(), Error> {
        for (frame, kept) in self.pairs(source, out, statics) {
            gpu.copy(batch, frame, 0, kept, 0, kept.size())?;
        }
        Ok(())
    }

    /// Records the kept frame's return in the place of the last one.
    pub fn restore<G: Gpu<Buffer = B>>(
        &self,
        gpu: &G,
        batch: &mut G::Batch,
        source: &GpuPicture<B>,
        out: &FrameOutput<B>,
        statics: &StaticMap<B>,
    ) -> Result<(), Error> {
        for (frame, kept) in self.pairs(source, out, statics) {
            gpu.copy(batch, kept, 0, frame, 0, kept.size())?;
        }
        Ok(())
    }
}

/// The frames that went out as they were coded, each known to once it is locked. Until then it may
/// yet be replaced, and the decoder would not have it where its header says.
///
/// Each is noted at its ticket modulo the length, further than the frames kept go back but after
/// loss upon loss: one whose note a later frame has taken counts as not sent.
#[derive(Debug)]
pub struct Sent([AtomicU64; 128]);

impl Default for Sent {
    fn default() -> Self {
        Self([const { AtomicU64::new(u64::MAX) }; 128])
    }
}

impl Sent {
    fn note(&self, ticket: u64) -> Option<&AtomicU64> {
        let len = self.0.len() as u64;
        self.0.get(usize::try_from(ticket % len).ok()?)
    }

    /// The frame `ticket` went out as it was coded.
    pub fn add(&self, ticket: u64) {
        if let Some(note) = self.note(ticket) {
            note.store(ticket, Ordering::Release);
        }
    }

    /// Whether the frame `ticket` is known to have gone out so.
    pub fn has(&self, ticket: u64) -> bool {
        self.note(ticket)
            .is_some_and(|note| note.load(Ordering::Acquire) == ticket)
    }
}

/// What a frame predicts from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Base {
    /// Nothing: a key frame, as the first is.
    #[default]
    Key,
    /// The frame before.
    Previous,
    /// The frame kept at this index.
    Kept(usize),
}

/// The frames the last one rests on, by ticket, and what the next one predicts from.
#[derive(Debug, Default)]
pub struct Chain {
    next: Base,
    /// The last frame that did not predict from the one before it, and the one it predicted from,
    /// `None` for a key frame. The last frame rests on every frame from `start` on and, if `on` is
    /// a frame, on that one and, for all this knows, on every one before; on none between.
    start: u64,
    on: Option<u64>,
    /// The frames kept.
    kept: [Option<u64>; KEPT],
}

impl Chain {
    /// What the next frame predicts from.
    pub const fn next(&self) -> Base {
        self.next
    }

    /// Where the frame `ticket` is kept, if it is.
    pub fn at(&self, ticket: u64) -> Option<usize> {
        self.kept.iter().position(|&kept| kept == Some(ticket))
    }

    /// Where the next frame, `ticket`, goes if it is one to keep: in a place left empty, or in that
    /// of the frame whose time is up first.
    pub fn place(&self, ticket: u64, key: bool) -> Option<usize> {
        if key {
            return Some(0);
        }
        if !ticket.is_multiple_of(INTERVAL) {
            return None;
        }
        let until = |kept: &Option<u64>| kept.map(|ticket| ticket + life(ticket));
        let first = self
            .kept
            .iter()
            .enumerate()
            .min_by_key(|(_, kept)| until(kept));
        first.map(|(at, _)| at)
    }

    /// Takes the frame `ticket`, coded from `base` and kept at `place`, and gives the ticket of the
    /// frame it predicts from, a key frame's its own.
    pub fn encoded(&mut self, ticket: u64, base: Base, place: Option<usize>) -> u64 {
        let on = match base {
            Base::Key => None,
            Base::Previous => Some(ticket - 1),
            Base::Kept(at) => self.kept.get(at).copied().flatten(),
        };
        if base != Base::Previous {
            (self.start, self.on) = (ticket, on);
        }
        if base == Base::Key {
            // It takes every slot of the decoder's.
            self.kept = [None; KEPT];
        }
        if let Some(kept) = place.and_then(|at| self.kept.get_mut(at)) {
            *kept = Some(ticket);
        }
        self.next = Base::Previous;
        on.unwrap_or(ticket)
    }

    /// The viewer has none of the frames `first` to `last`: the next frame predicts from the
    /// newest kept one before all of those that the last one rests on, and is a key frame if there
    /// is none. Only frames known to be `sent` count; and if the last recovery frame is not, none
    /// from before it: the key frame that may replace it takes every slot of the decoder's.
    pub fn invalidate(&mut self, first: u64, last: u64, sent: &Sent) {
        let lost = if self.on.is_some_and(|on| first <= on) {
            first
        } else {
            first.max(self.start)
        };
        if lost > last {
            return;
        }
        let from = if sent.has(self.start) { 0 } else { self.start };
        for kept in &mut self.kept {
            *kept = kept.filter(|&ticket| (from..lost).contains(&ticket) && sent.has(ticket));
        }
        let left = self.kept.iter().enumerate();
        let newest = left.filter_map(|(at, kept)| Some(((*kept)?, at))).max();
        self.next = newest.map_or(Base::Key, |(_, at)| Base::Kept(at));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A session's frames: their chain, those sent, and the next one's ticket.
    #[derive(Default)]
    struct Stream {
        chain: Chain,
        sent: Sent,
        next: u64,
    }

    impl Stream {
        /// One of `frames` frames, the first a key frame.
        fn new(frames: u64) -> Self {
            let mut stream = Self::default();
            let before = (0..frames).map(|n| n.saturating_sub(1));
            assert!(stream.code(frames).into_iter().eq(before));
            stream
        }

        /// Codes the next `frames` frames and sends each, and gives their references.
        fn code(&mut self, frames: u64) -> Vec<u64> {
            let mut code = || {
                let reference = self.encode(self.chain.next());
                self.sent.add(self.next - 1);
                reference
            };
            (0..frames).map(|_| code()).collect()
        }

        /// Codes the next frame from `base`, and gives its reference.
        fn encode(&mut self, base: Base) -> u64 {
            let place = self.chain.place(self.next, base == Base::Key);
            let reference = self.chain.encoded(self.next, base, place);
            self.next += 1;
            reference
        }

        fn lose(&mut self, first: u64, last: u64) {
            self.chain.invalidate(first, last, &self.sent);
        }

        fn kept(&self) -> Vec<u64> {
            let mut kept: Vec<u64> = self.chain.kept.into_iter().flatten().collect();
            kept.sort_unstable();
            kept
        }
    }

    #[test]
    fn every_fourth_frame_is_kept_and_every_sixteenth_for_longer() {
        let kept = |frames| Stream::new(frames).kept();
        assert_eq!(kept(4), [0]);
        assert_eq!(kept(27), [0, 4, 8, 12, 16, 20, 24]);
        assert_eq!(kept(29), [0, 8, 12, 16, 20, 24, 28]);
        assert_eq!(kept(64), [0, 16, 32, 48, 52, 56, 60]);
        assert_eq!(kept(65), [16, 32, 48, 52, 56, 60, 64]);
        // From then on, all of the last three of the frames kept and back to 48 frames ago or more,
        // each known to be sent for as long.
        for frames in 65..200 {
            let mut stream = Stream::new(frames);
            let (kept, last) = (stream.kept(), (frames - 1) / 4 * 4);
            assert!(kept.ends_with(&[last - 8, last - 4, last]), "{kept:?}");
            assert!(kept[0] + 48 <= last, "{kept:?}");
            stream.lose(kept[0] + 1, frames - 1);
            assert_eq!(stream.code(1), [kept[0]]);
        }
        // The one a recovery frame came from stays until the empty places are taken.
        let mut stream = Stream::new(80);
        for _ in 0..2 {
            stream.lose(17, stream.next - 1);
            assert_eq!(stream.code(16)[0], 16);
        }
        // A key frame between them too, and nothing from before it.
        let mut stream = Stream::new(14);
        stream.encode(Base::Key);
        stream.code(3);
        let Chain { kept, .. } = stream.chain;
        assert_eq!(kept[..3], [Some(14), Some(16), None]);
        assert_eq!((stream.chain.at(16), stream.chain.at(15)), (Some(1), None));
    }

    #[test]
    fn the_newest_frame_before_the_loss_is_the_next_ones_reference() {
        for (first, reference) in [(19, 16), (17, 16), (16, 12), (13, 12), (5, 4)] {
            let mut stream = Stream::new(20);
            stream.lose(first, 19);
            assert_eq!(stream.code(2), [reference, 20], "{first}");
        }
        // Nothing that old is kept: a key frame.
        let mut stream = Stream::new(22);
        stream.lose(0, 21);
        assert_eq!(stream.code(2), [22, 22]);
        assert_eq!(stream.kept(), [22]);
    }

    #[test]
    fn only_frames_the_last_one_rests_on_are_lost() {
        let mut stream = Stream::new(20);
        stream.lose(18, 19);
        assert_eq!(stream.code(3), [16, 20, 21]);
        // Reported again, with or without the frames after: nothing it rests on.
        for (first, last) in [(18, 18), (18, 19), (17, 19), (17, 17)] {
            stream.lose(first, last);
            assert_eq!(stream.chain.next(), Base::Previous, "{first} to {last}");
        }
        // With the recovery frame, or a later one: the frame it came from still stands.
        stream.lose(18, 20);
        assert_eq!(stream.code(1), [16]);
        // With that frame, none from it on does.
        stream.lose(16, 18);
        assert_eq!(stream.code(1), [12]);
    }

    #[test]
    fn only_frames_known_to_be_sent_are_taken() {
        assert!(!Sent::default().has(0));
        // Frame 16 is kept but in flight, or was replaced.
        let recovered = || {
            let mut stream = Stream::new(16);
            while stream.next < 19 {
                stream.encode(Base::Previous);
            }
            stream.lose(17, 18);
            assert_eq!(stream.encode(stream.chain.next()), 12);
            stream
        };
        // The recovery frame 19 is too, and nothing from before it is taken until it is sent.
        for (sent, reference) in [(false, 20), (true, 8)] {
            let mut stream = recovered();
            if sent {
                stream.sent.add(19);
            }
            stream.lose(10, 19);
            assert_eq!(stream.code(1), [reference], "{sent}");
        }
        // The frames after it are.
        let mut stream = recovered();
        stream.code(5);
        stream.lose(22, 24);
        assert_eq!(stream.code(1), [20]);
    }

    #[test]
    fn reports_before_the_next_frame_add_up() {
        // The oldest loss counts, whichever comes first.
        for reports in [[(15, 15), (18, 18)], [(18, 18), (15, 15)]] {
            let mut stream = Stream::new(20);
            for (first, last) in reports {
                stream.lose(first, last);
            }
            assert_eq!(stream.code(1), [12]);
        }
        // A key frame asked for meanwhile settles them.
        let mut stream = Stream::new(20);
        stream.lose(18, 18);
        stream.encode(Base::Key);
        assert_eq!(stream.code(1), [20]);
        stream.lose(5, 19);
        assert_eq!(stream.chain.next(), Base::Previous);
    }
}

//! Where the tile writer's bool symbols go: into the bool coder, with the frame's probabilities,
//! or into counts per probability slot, from which the frame's updates are chosen
//! ([`crate::updates`]).

use crate::bool_coder::{BoolWriter, HALF, Prob};
use crate::probs::Table;
use crate::updates::Counts;

pub(crate) trait Sink {
    /// A bool coded with `prob`, which no header updates.
    fn fixed(&mut self, bit: bool, prob: Prob);

    /// A bool coded with the frame's probability in `slot` ([`crate::probs::slot`]).
    fn slot(&mut self, bit: bool, slot: usize);

    /// The bits coded so far ([`BoolWriter::position`]); 0 while counting.
    fn position(&self) -> u64;

    /// An equiprobable bit.
    fn bit(&mut self, bit: bool) {
        self.fixed(bit, HALF);
    }
}

/// Codes the symbols, with the frame's probabilities.
pub(crate) struct Coder<'a, 'w> {
    pub(crate) w: &'a mut BoolWriter<'w>,
    pub(crate) table: &'a Table,
}

impl Sink for Coder<'_, '_> {
    fn fixed(&mut self, bit: bool, prob: Prob) {
        self.w.write(bit, prob);
    }

    fn slot(&mut self, bit: bool, slot: usize) {
        self.w.write(bit, self.table.get(slot));
    }

    fn position(&self) -> u64 {
        self.w.position()
    }
}

/// Counts the symbols coded with each slot's probability.
pub(crate) struct Counter<'a> {
    pub(crate) counts: &'a mut Counts,
}

impl Sink for Counter<'_> {
    fn fixed(&mut self, _: bool, _: Prob) {}

    fn slot(&mut self, bit: bool, slot: usize) {
        self.counts.add(slot, bit);
    }

    fn position(&self) -> u64 {
        0
    }
}

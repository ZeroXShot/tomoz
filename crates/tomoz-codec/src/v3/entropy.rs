//! Entropy layer of `TMZ3`: how a sample becomes symbols given its predicted
//! mean and scale, and how the symbols of a block become bytes.
//!
//! A block has static statistics, a stream of rANS symbols and another one of
//! raw bits. Each strip of columns has its own rANS state.

use std::array::from_fn;

use tomoz_entropy::{
    BitReader, BitWriter, InterleavedDecoder, InterleavedEncoder, RANS_PROB_BITS, RANS_PROB_SCALE, RansTable,
};
use tomoz_nn::{Lanes, Limits, Predictions};

use crate::Error;

/// Column strips of a tile, coded independently within a row.
pub(super) const STRIPS: usize = 4;

/// Contexts of the residual tokens: twelve scales below one unit times four
/// distances of the mean to the predicted sample, then one per 1/8 octave.
const CONTEXTS: usize = 160;
const FINE_CONTEXTS: usize = 48;
const TOKENS: usize = 16;
/// Largest number of low-order bits that are not modelled.
const MAX_SHIFT: i32 = 14;

/// Most tables that a block may have; with the one of samples that need none,
/// a slot of any of them has a 16-bit number.
const MAX_TABLES: usize = 63;

/// Contexts of the flat flag and of the zero flag. The first one of each
/// stands for samples without the flag.
const FLAT_CONTEXTS: usize = 5;
const ZERO_CONTEXTS: usize = 36;

/// Flags share the numbering of the token contexts, after them.
const FIRST_FLAT: usize = CONTEXTS;
const FIRST_ZERO: usize = FIRST_FLAT + FLAT_CONTEXTS;
const ALL_CONTEXTS: usize = FIRST_ZERO + ZERO_CONTEXTS;

/// First quotient and number of extra bits of every token but the last one,
/// which escapes from [`ESCAPE`] on.
const FIRST: [u32; TOKENS] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 17, 25, 41];
const EXTRA: [u32; TOKENS] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 0];
const ESCAPE: u32 = FIRST[TOKENS - 1];
const TOKEN_OF: [u8; ESCAPE as usize] = {
    let mut table = [0; ESCAPE as usize];
    let mut token = 0;
    while token + 1 < TOKENS {
        let mut q = FIRST[token];
        while q < FIRST[token + 1] {
            table[q as usize] = token as u8;
            q += 1;
        }
        token += 1;
    }
    table
};

/// Least and largest log-scale (1/8 octaves) that make a difference.
const LOWEST: i32 = -16;
const HIGHEST: i32 = 119;
/// Classes of predictions (see `tomoz_nn::Predictions`).
const CLASSES: usize = 8 * (HIGHEST - LOWEST + 1) as usize;
/// Class of the samples that a flag has coded.
pub(super) const KNOWN: i32 = CLASS_MASK as i32;
const CLASS_MASK: usize = CLASSES.next_power_of_two() - 1;

/// Limits of the predictions of samples up to `max`.
pub(super) fn limits(max: i32) -> Limits {
    Limits { top16: 16 * max, lowest: LOWEST, highest: HIGHEST }
}

/// Classes from here on have at least a log-scale.
pub(super) fn first_class(log_scale8: i32) -> i32 {
    8 * (log_scale8 - LOWEST).max(0)
}

/// Log-scale of a class (1/8 octaves).
pub(super) fn log_scale_of(class: i32) -> i32 {
    class / 8 + LOWEST
}

/// Context and number of low-order bits that are not modelled for every
/// class.
const CELL: [(u8, u8); CLASSES] = {
    let mut table = [(0, 0); CLASSES];
    let mut i = 0;
    while i < CLASSES {
        let (scale, above) = (i / 8, i % 8);
        let distance = if above < 4 { above } else { 7 - above };
        let log_scale8 = scale as i32 + LOWEST;
        table[i] = if log_scale8 < 8 {
            ((scale / 2 * 4 + distance) as u8, 0)
        } else {
            let shift = if log_scale8 / 8 < MAX_SHIFT { log_scale8 / 8 } else { MAX_SHIFT };
            ((FINE_CONTEXTS - 8 + log_scale8 as usize) as u8, shift as u8)
        };
        i += 1;
    }
    table
};

/// How many samples there are on both sides of a mean at the same distance,
/// given the largest integer up to it.
#[inline(always)]
fn pairs<const N: usize, T: Lanes<N>>(floor: T, low: T, max: T) -> T {
    (floor - low + T::splat(1)).min(max - floor)
}

/// Numbers the possible samples, `low` (0 or 1) to `max`, given their mean in
/// units of 1/16: samples at growing distances of the mean, the nearer side
/// first; once a side is exhausted, those on the other one.
#[inline(always)]
pub(super) fn fold<const N: usize, T: Lanes<N>>(value: T, mean16: T, low: T, max: T) -> T {
    let (floor, upwards) = (mean16.shr::<4>(), mean16.shr::<3>() & T::splat(1));
    let e = value - floor - T::splat(1);
    let below = e.shr::<31>();
    // Samples between the mean and this one.
    let nearer = e ^ below;
    let pairs = pairs(floor, low, max);
    let side = (T::splat(1) + below) ^ upwards;
    nearer.less(pairs).select(nearer.shl::<1>() + side, pairs + nearer)
}

/// Inverse of [`fold`] for numbers up to `max - low`.
#[inline(always)]
pub(super) fn unfold<const N: usize, T: Lanes<N>>(u: T, mean16: T, low: T, max: T) -> T {
    let (floor, downwards) = (mean16.shr::<4>(), T::splat(8).unless(mean16.has(T::splat(8))).shr::<3>());
    let pairs = pairs(floor, low, max);
    let near = u.shr::<1>() ^ (u ^ downwards).has(T::splat(1));
    let further = u - pairs;
    let far = further ^ (max - floor).less(floor - low + T::splat(1));
    floor + T::splat(1) + further.less(pairs).select(near, far)
}

/// Context of the flat flag, given the mask of the samples whose left
/// neighbour it coded.
#[inline(always)]
pub(super) fn flat_context<const N: usize, T: Lanes<N>>(three_d: bool, was_flat: T) -> T {
    T::splat(i32::from(three_d) * 2 + 1) - was_flat
}

/// Context of the zero flag: how many octaves the mean is above the scale, and
/// how many of the five neighbours are zero (at least one is).
#[inline(always)]
pub(super) fn zero_context<const N: usize, T: Lanes<N>>(p: &Predictions<T>) -> T {
    let scale = (p.class.shr::<3>() + T::splat(LOWEST)).shr::<3>().clamp(T::splat(0), T::splat(MAX_SHIFT));
    let mean = (p.mean16 | T::splat(1)).log2_8().shr::<3>();
    let octaves = (mean - scale - T::splat(1)).clamp(T::splat(0), T::splat(5));
    octaves.shl::<2>() + octaves.shl::<1>() + p.zeros
}

/// `(10 - log2(f)) * 2^12` for a frequency `f` out of 1024: the cost of a
/// symbol in 1/4096 bits.
const COST: [u16; RANS_PROB_SCALE as usize + 1] = {
    let mut table = [0; RANS_PROB_SCALE as usize + 1];
    let mut f = 1;
    while f <= RANS_PROB_SCALE {
        // Binary digits of the logarithm by repeated squaring.
        let exponent = f.ilog2();
        let mut m = (f as u64) << (30 - exponent);
        let mut digits = 0u32;
        let mut i = 0;
        while i < 13 {
            m = (m * m) >> 30;
            digits <<= 1;
            if m >= 1 << 31 {
                m >>= 1;
                digits |= 1;
            }
            i += 1;
        }
        table[f as usize] = (((10 - exponent) << 12) - ((digits + 1) >> 1)) as u16;
        f += 1;
    }
    table
};

type Counts = [u32; TOKENS];

/// Contexts that share a table.
struct Group {
    first: usize,
    counts: Counts,
    cost: u64,
}

/// Cost of coding symbols with these counts and of the table to do it, in
/// 1/4096 bits.
fn cost(counts: &Counts) -> u64 {
    let Some(freq) = RansTable::normalize_counts(counts) else { return 0 };
    let present = freq.iter().filter(|&&f| f > 0).count() as u64;
    let long = freq.iter().filter(|&&f| f >= 128).count() as u64;
    let table = 16 + 8 * (present - 1 + long);
    let symbols = counts.iter().zip(&freq).map(|(&n, &f)| u64::from(n) * u64::from(COST[usize::from(f)]));
    symbols.sum::<u64>() + (table << 12)
}

fn sum(a: &Counts, b: &Counts) -> Counts {
    from_fn(|i| a[i] + b[i])
}

/// Joins neighbouring contexts as long as that saves bits, those that save
/// most first, or there are more than [`MAX_TABLES`].
fn group(counts: &[Counts]) -> Vec<Group> {
    let used = counts.iter().enumerate().filter(|(_, c)| c.iter().any(|&n| n > 0));
    let mut groups: Vec<Group> = used.map(|(first, &counts)| Group { first, counts, cost: cost(&counts) }).collect();
    let joint = |a: &Group, b: &Group| cost(&sum(&a.counts, &b.counts));
    let mut joined: Vec<u64> = groups.windows(2).map(|g| joint(&g[0], &g[1])).collect();
    loop {
        let saved = |i: usize| (groups[i].cost + groups[i + 1].cost).wrapping_sub(joined[i]) as i64;
        // The first one of those that save most.
        let best = (0..joined.len()).rev().max_by_key(|&i| saved(i));
        let Some(i) = best.filter(|&i| saved(i) > 0 || groups.len() > MAX_TABLES) else { return groups };
        let next = groups.remove(i + 1);
        groups[i].counts = sum(&groups[i].counts, &next.counts);
        groups[i].cost = joined.remove(i);
        if i > 0 {
            joined[i - 1] = joint(&groups[i - 1], &groups[i]);
        }
        if i < joined.len() {
            joined[i] = joint(&groups[i], &groups[i + 1]);
        }
    }
}

/// Bits of the flags that start a block.
const HAS_FLAT: u8 = 1;
const HAS_ZERO: u8 = 2;

/// How often every symbol appears in every context.
type Statistics = [u32; ALL_CONTEXTS * TOKENS];

/// What becomes of the samples of a row, strip by strip from left to right.
pub(super) trait Sink {
    /// The next sample of `strip` has the flat flag, which codes it alone
    /// unless it `differs`.
    fn flat(&mut self, strip: usize, context: i32, differs: bool);
    /// Likewise with the zero flag.
    fn zero(&mut self, strip: usize, context: i32, differs: bool);
    /// The next sample of `strip` is coded as a number (see [`fold`]) given
    /// the class of its prediction.
    fn number(&mut self, strip: usize, class: i32, u: i32);
    /// The mean (in units of 1/16) and the class that the next sample of
    /// `strip` is predicted to have, before what codes it.
    #[inline(always)]
    fn predicted(&mut self, _strip: usize, _mean16: i32, _class: i32) {}
}

/// Symbols of a block until their statistics are known.
pub(super) struct BlockEncoder {
    /// `(strip * 2^LANE) + context * TOKENS + symbol`, in coding order.
    symbols: Vec<u16>,
    bits: BitWriter,
    statistics: Box<Statistics>,
    rans: InterleavedEncoder<STRIPS>,
}

const LANE: u32 = 14;
const _: () = assert!(ALL_CONTEXTS * TOKENS <= 1 << LANE && STRIPS << LANE <= 1 << u16::BITS);

impl Sink for BlockEncoder {
    #[inline(always)]
    fn flat(&mut self, strip: usize, context: i32, differs: bool) {
        self.put(strip, FIRST_FLAT + context as usize, usize::from(differs));
    }

    #[inline(always)]
    fn zero(&mut self, strip: usize, context: i32, differs: bool) {
        self.put(strip, FIRST_ZERO + context as usize, usize::from(differs));
    }

    #[inline(always)]
    fn number(&mut self, strip: usize, class: i32, u: i32) {
        let u = u as u32;
        let (context, shift) = CELL[class as usize];
        let (context, shift) = (usize::from(context), u32::from(shift));
        if let Some(&token) = TOKEN_OF.get((u >> shift) as usize) {
            let token = usize::from(token);
            self.put(strip, context, token);
            self.bits.write(u - (FIRST[token] << shift), EXTRA[token] + shift);
        } else {
            self.put(strip, context, TOKENS - 1);
            self.escape(shift, u);
        }
    }
}

impl BlockEncoder {
    /// For blocks of about `samples` samples.
    pub(super) fn new(samples: usize) -> Self {
        Self {
            symbols: Vec::with_capacity(samples),
            bits: BitWriter::with_capacity(samples / 2),
            statistics: vec![0; ALL_CONTEXTS * TOKENS].into_boxed_slice().try_into().expect("same length"),
            rans: InterleavedEncoder::with_capacity(samples / 4),
        }
    }

    #[inline(always)]
    fn put(&mut self, strip: usize, context: usize, symbol: usize) {
        let s = context * TOKENS + symbol;
        self.symbols.push((strip << LANE | s) as u16);
        self.statistics[s] += 1;
    }

    #[cold]
    #[inline(never)]
    fn escape(&mut self, shift: u32, u: u32) {
        let n = ((u >> shift) - ESCAPE + 1).ilog2();
        self.bits.write(n, 4);
        self.bits.write(u - (((1 << n) + ESCAPE - 1) << shift), n + shift);
    }

    /// Writes the block to `out` and starts another one.
    pub(super) fn finish_into(&mut self, out: &mut Vec<u8>) {
        let (counts, _) = self.statistics.as_chunks::<TOKENS>();
        // Start and frequency of every symbol.
        let mut ranges = [[(0u16, 0u16); TOKENS]; ALL_CONTEXTS];
        // Probability of the first outcome of every flag, out of 1024.
        let mut flags = [None; FLAT_CONTEXTS + ZERO_CONTEXTS];
        for (i, p) in flags.iter_mut().enumerate() {
            let context = FIRST_FLAT + i;
            let (no, yes) = (u64::from(counts[context][0]), u64::from(counts[context][1]));
            let scale = u64::from(RANS_PROB_SCALE);
            if let Some(q) = (no * scale + (no + yes) / 2).checked_div(no + yes) {
                let q = q.clamp(1, scale - 1) as u16;
                *p = Some(q);
                ranges[context][0] = (0, q);
                ranges[context][1] = (q, RANS_PROB_SCALE as u16 - q);
            }
        }
        let (flat, zero) = flags.split_at(FLAT_CONTEXTS);
        let (flat, zero) = (&flat[1..], &zero[1..]);
        let has = |flags: &[Option<u16>], bit: u8| if flags.iter().any(Option::is_some) { bit } else { 0 };
        out.push(has(flat, HAS_FLAT) | has(zero, HAS_ZERO));
        for flags in [flat, zero] {
            if flags.iter().any(Option::is_some) {
                write_bitmap(out, flags.iter().map(Option::is_some));
                flags.iter().flatten().for_each(|p| out.extend_from_slice(&p.to_le_bytes()));
            }
        }
        let groups = group(&counts[..CONTEXTS]);
        write_bitmap(out, (0..CONTEXTS).map(|c| groups.iter().any(|g| g.first == c)));
        for (i, g) in groups.iter().enumerate() {
            let mut table = RansTable::<TOKENS>::empty();
            if let Some(freq) = RansTable::normalize_counts(&g.counts)
                && table.fill_encode_freqs(freq)
            {
                table.write(out);
            }
            let end = groups.get(i + 1).map_or(CONTEXTS, |g| g.first);
            ranges[g.first..end].fill(from_fn(|t| (table.start[t], table.freq[t])));
        }
        let ranges = ranges.as_flattened();
        for &s in self.symbols.iter().rev() {
            let (start, freq) = ranges[usize::from(s) % (1 << LANE)];
            self.rans.put(usize::from(s >> LANE), u32::from(start), u32::from(freq));
        }
        self.symbols.clear();
        let lengths = out.len();
        out.extend_from_slice(&[0; 8]);
        self.rans.finish_into(out);
        let coded = out.len() - lengths - 8;
        let raw = self.bits.finish_slice();
        out.extend_from_slice(raw);
        out[lengths..lengths + 4].copy_from_slice(&(coded as u32).to_le_bytes());
        out[lengths + 4..lengths + 8].copy_from_slice(&(raw.len() as u32).to_le_bytes());
        self.bits.reset();
        self.statistics.fill(0);
    }
}

fn write_bitmap(out: &mut Vec<u8>, bits: impl ExactSizeIterator<Item = bool>) {
    let start = out.len();
    out.resize(start + bits.len().div_ceil(8), 0);
    bits.enumerate().filter(|(_, b)| *b).for_each(|(i, _)| out[start + i / 8] |= 1 << (i % 8));
}

/// What a decoder needs to know of the symbol at every slot of a context: its
/// frequency (11 bits), how far the slot is from its start (10), the first
/// quotient (6) and the number of extra bits (3) of the token, and whether it
/// is an escape.
type Slots = [u32; RANS_PROB_SCALE as usize];

const BIAS: u32 = 11;
const QUOTIENT: u32 = 21;
const BITS: u32 = 27;
const ESCAPES: u32 = 30;

fn slots(table: &RansTable<TOKENS>) -> Slots {
    let mut slots = [0; RANS_PROB_SCALE as usize];
    for token in 0..TOKENS {
        let (start, freq) = (u32::from(table.start[token]), u32::from(table.freq[token]));
        let escapes = u32::from(token + 1 == TOKENS);
        let entry = freq | (FIRST[token] << QUOTIENT) | (EXTRA[token] << BITS) | (escapes << ESCAPES);
        for bias in 0..freq {
            slots[(start + bias) as usize] = entry | (bias << BIAS);
        }
    }
    slots
}

/// Statistics of a block.
pub(super) struct Tables {
    /// Tables one after the other. The first one stands for samples that a
    /// flag has coded: its only symbol leaves the stream as it is.
    slots: Box<[u32; 1 << u16::BITS]>,
    /// First slot of its table and shift of every class.
    cells: [(u16, u16); CLASS_MASK + 1],
    /// Probabilities that a flag is not set. That of samples without the flag
    /// is zero, which again leaves the stream as it is.
    flat: [u16; FLAT_SLOTS],
    zero: [u16; ZERO_SLOTS],
}

/// Room for the contexts of the flags; powers of two spare checks.
const FLAT_SLOTS: usize = FLAT_CONTEXTS.next_power_of_two();
const ZERO_SLOTS: usize = ZERO_CONTEXTS.next_power_of_two();
const _: () = assert!((MAX_TABLES + 1) << RANS_PROB_BITS == 1 << u16::BITS);

impl Tables {
    pub(super) fn new() -> Self {
        let mut tables = Self {
            slots: vec![0; 1 << u16::BITS].into_boxed_slice().try_into().expect("same length"),
            cells: [(0, 0); CLASS_MASK + 1],
            flat: [0; FLAT_SLOTS],
            zero: [0; ZERO_SLOTS],
        };
        let mut only = RansTable::empty();
        only.freq[0] = RANS_PROB_SCALE as u16;
        tables.set(0, &only);
        tables
    }

    fn set(&mut self, i: usize, table: &RansTable<TOKENS>) {
        self.slots[i << RANS_PROB_BITS..][..RANS_PROB_SCALE as usize].copy_from_slice(&slots(table));
    }

    fn read(&mut self, r: &mut Reader<'_>) -> Result<(), Error> {
        let flags = r.take(1)?[0];
        if flags & !(HAS_FLAT | HAS_ZERO) != 0 {
            return Err(Error::Corrupt("unknown block flags"));
        }
        for (bit, probabilities) in
            [(HAS_FLAT, &mut self.flat[1..FLAT_CONTEXTS]), (HAS_ZERO, &mut self.zero[1..ZERO_CONTEXTS])]
        {
            // Contexts without a probability do not appear in valid data.
            probabilities.fill(RANS_PROB_SCALE as u16 / 2);
            if flags & bit != 0 {
                let present = r.bitmap(probabilities.len())?;
                for (_, p) in probabilities.iter_mut().enumerate().filter(|(i, _)| present & (1 << i) != 0) {
                    *p = r.u16()?;
                    if *p == 0 || u32::from(*p) >= RANS_PROB_SCALE {
                        return Err(Error::Corrupt("probability out of range"));
                    }
                }
            }
        }
        let mut starts = [0; CONTEXTS.div_ceil(32)];
        for word in &mut starts {
            *word = r.bitmap(32)?;
        }
        if starts.iter().map(|word: &u64| word.count_ones() as usize).sum::<usize>() > MAX_TABLES {
            return Err(Error::Corrupt("too many tables"));
        }
        let mut table = RansTable::empty();
        let mut used = 0;
        let mut of = [0; CONTEXTS];
        for (c, of) in of.iter_mut().enumerate() {
            if starts[c / 32] & (1 << (c % 32)) != 0 {
                if !table.read_into(r.bytes, &mut r.at) {
                    return Err(Error::Corrupt("invalid table"));
                }
                used += 1;
                self.set(used, &table);
            }
            // Contexts before the first table do not appear in valid data
            // either.
            *of = (used << RANS_PROB_BITS) as u16;
        }
        for (cell, (context, shift)) in self.cells.iter_mut().zip(CELL) {
            *cell = (of[usize::from(context)], shift.into());
        }
        Ok(())
    }
}

/// Reads the parts of a tile.
pub(super) struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    pub(super) fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, at: 0 }
    }

    pub(super) fn is_at_end(&self) -> bool {
        self.at == self.bytes.len()
    }

    pub(super) fn take(&mut self, n: usize) -> Result<&'a [u8], Error> {
        let end = self.at.checked_add(n).ok_or(Error::Corrupt("truncated tile"))?;
        let out = self.bytes.get(self.at..end).ok_or(Error::Corrupt("truncated tile"))?;
        self.at = end;
        Ok(out)
    }

    pub(super) fn u16(&mut self) -> Result<u16, Error> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    pub(super) fn u32(&mut self) -> Result<u32, Error> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    /// `n <= 64` bits, padded with zeros to whole bytes.
    fn bitmap(&mut self, n: usize) -> Result<u64, Error> {
        let bits = self.take(n.div_ceil(8))?.iter().rev().fold(0, |bits, &b| (bits << 8) | u64::from(b));
        if n < 64 && bits >> n != 0 {
            return Err(Error::Corrupt("invalid bitmap"));
        }
        Ok(bits)
    }

    /// Reads the statistics of a block into `tables` and opens its streams.
    pub(super) fn block(&mut self, tables: &mut Tables) -> Result<BlockDecoder<'a>, Error> {
        tables.read(self)?;
        let (coded, raw) = (self.u32()? as usize, self.u32()? as usize);
        let rans = InterleavedDecoder::new(self.take(coded)?).map_err(|_| Error::Corrupt("invalid rANS stream"))?;
        Ok(BlockDecoder { rans, bits: BitReader::new(self.take(raw)?) })
    }
}

/// The streams of a block being decoded. A step decodes the next sample of `N`
/// strips, from the strip `first` on.
pub(super) struct BlockDecoder<'a> {
    rans: InterleavedDecoder<'a, STRIPS>,
    bits: BitReader<'a>,
}

impl BlockDecoder<'_> {
    /// Decodes a flag of each sample: 0 if it is set, else -1.
    #[inline(always)]
    fn unset<const N: usize, T: Lanes<N>>(&mut self, first: usize, probabilities: [u16; N]) -> T {
        let slots = self.rans.slots::<N>(first);
        let (slot, p) = (T::from(slots.map(|s| s as i32)), T::from(probabilities.map(i32::from)));
        let unset = slot.less(p);
        // The range of the set flag starts at `p` instead of zero.
        let freq: [i32; N] = unset.select(p, T::splat(RANS_PROB_SCALE as i32) - p).into();
        let bias: [i32; N] = (slot - p.unless(unset)).into();
        self.rans.advance_mostly::<N>(first, from_fn(|i| (freq[i] as u32, bias[i] as u32)));
        unset
    }

    /// Whether the flat flag is unset, which it never is in the context 0.
    #[inline(always)]
    pub(super) fn flat<const N: usize, T: Lanes<N>>(&mut self, tables: &Tables, first: usize, contexts: T) -> T {
        self.unset(first, contexts.into().map(|c| tables.flat[c as usize % FLAT_SLOTS]))
    }

    /// Whether the zero flag is unset, which it never is in the context 0.
    #[inline(always)]
    pub(super) fn zero<const N: usize, T: Lanes<N>>(&mut self, tables: &Tables, first: usize, contexts: T) -> T {
        self.unset(first, contexts.into().map(|c| tables.zero[c as usize % ZERO_SLOTS]))
    }

    /// The numbers of samples given the classes of their predictions; zero for
    /// [`KNOWN`].
    #[inline(always)]
    pub(super) fn numbers<const N: usize>(&mut self, tables: &Tables, first: usize, classes: [i32; N]) -> [i32; N] {
        let cells = classes.map(|class| tables.cells[class as usize & CLASS_MASK]);
        let slots = self.rans.slots::<N>(first);
        let entries: [u32; N] = from_fn(|i| tables.slots[usize::from(cells[i].0 | slots[i] as u16)]);
        self.rans.advance(first, entries.map(|e| (e % (1 << BIAS), (e >> BIAS) % (1 << (QUOTIENT - BIAS)))));
        if entries.iter().fold(0, |any, e| any | e) >> ESCAPES != 0 {
            return self.escaped(entries, cells.map(|cell| cell.1.into()));
        }
        let bits: [u32; N] = from_fn(|i| (entries[i] >> BITS) + u32::from(cells[i].1));
        let extra = self.bits.read_each(bits);
        from_fn(|i| {
            let quotient = (entries[i] >> QUOTIENT) % (1 << (BITS - QUOTIENT));
            ((quotient << cells[i].1) + extra[i]) as i32
        })
    }

    /// The numbers of samples, some of which have the last token.
    #[cold]
    #[inline(never)]
    fn escaped<const N: usize>(&mut self, entries: [u32; N], shifts: [u32; N]) -> [i32; N] {
        from_fn(|i| {
            let (entry, shift) = (entries[i], shifts[i]);
            let u = if entry >> ESCAPES != 0 {
                let n = self.bits.read(4);
                (((1 << n) + ESCAPE - 1) << shift) + self.bits.read(n + shift)
            } else {
                let quotient = (entry >> QUOTIENT) % (1 << (BITS - QUOTIENT));
                (quotient << shift) + self.bits.read((entry >> BITS) + shift)
            };
            u as i32
        })
    }

    /// Checks that the streams end where they should.
    pub(super) fn finish(self) -> Result<(), Error> {
        self.rans.finish().map_err(|_| Error::Corrupt("rANS stream does not end cleanly"))?;
        self.bits.finish().map_err(|_| Error::Corrupt("bit stream does not end cleanly"))
    }
}

#[cfg(test)]
mod tests {
    use tomoz_nn::{Four, One};

    use super::*;

    fn one(value: i32) -> One {
        One::from([value])
    }

    fn alone(value: One) -> i32 {
        <[i32; 1]>::from(value)[0]
    }

    #[test]
    fn folding_is_a_bijection() {
        for max in [0, 1, 2, 7, 30] {
            for low in 0..=max.min(1) {
                for mean16 in 0..=16 * max {
                    let number = |v| alone(fold(one(v), one(mean16), one(low), one(max)));
                    let mut seen: Vec<i32> = (low..=max).map(number).collect();
                    for (v, &u) in (low..=max).zip(&seen) {
                        assert_eq!(alone(unfold(one(u), one(mean16), one(low), one(max))), v);
                    }
                    seen.sort_unstable();
                    assert!(seen.iter().copied().eq(0..=max - low), "{mean16} {low} {max} {seen:?}");
                    // The nearest sample comes first, then the next one.
                    let nearest = (mean16 + 8) >> 4;
                    let next = 2 * (mean16 >> 4) + 1 - nearest;
                    if nearest.min(next) >= low && nearest.max(next) <= max {
                        assert_eq!((number(nearest), number(next)), (0, 1), "{mean16} {low} {max}");
                    }
                }
            }
        }
    }

    #[test]
    fn contexts_are_in_range() {
        let mut last = 0;
        for class in 0..CLASSES as i32 {
            let (context, shift) = CELL[class as usize];
            assert!(usize::from(context) < CONTEXTS && i32::from(shift) <= MAX_SHIFT);
            assert!(class >= first_class(8) || shift == 0);
            for zeros in 1..=5 {
                let p = Predictions { mean16: one(1000 * class), class: one(class), zeros: one(zeros) };
                assert!((1..ZERO_CONTEXTS as i32).contains(&alone(zero_context(&p))));
            }
            if class % 8 == 0 {
                assert!(context >= last);
                last = context;
            }
        }
        assert_eq!(usize::from(last), CONTEXTS - 1);
        let of = |l: i32| CELL[first_class(l) as usize];
        assert_eq!((of(-16), of(7), of(8), of(119)), ((0, 0), (44, 0), (48, 1), (159, 14)));
        assert_eq!((first_class(-100), first_class(4)), (0, 160));
        // The mean is as far from the integer below as from the one above.
        let distances = |class: usize| [0, 7, 1, 6, 2, 5, 3, 4].map(|above| CELL[class + above].0);
        assert_eq!(distances(16), [4, 4, 5, 5, 6, 6, 7, 7]);
        let contexts = [(false, 0), (false, -1), (true, 0), (true, -1)];
        assert_eq!(contexts.map(|(three_d, was)| alone(flat_context(three_d, one(was)))), [1, 2, 3, 4]);
    }

    #[test]
    fn costs_are_logarithms() {
        for f in 1..=RANS_PROB_SCALE {
            let exact = (10.0 - f64::from(f).log2()) * 4096.0;
            assert!((f64::from(COST[f as usize]) - exact).abs() <= 1.0, "{f}");
        }
    }

    /// Any symbols, escapes and flags survive, whatever the statistics.
    #[test]
    fn blocks_roundtrip() {
        let mut state = 1u64;
        let mut random = |n: usize| {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            ((state >> 33) % n as u64) as i32
        };
        let mut encoder = BlockEncoder::new(100);
        let mut tables = Tables::new();
        for steps in [0, 1, 40, 3000, 20_000] {
            // Every step codes a symbol in every strip, or only in the last.
            let mut step = |n: usize| -> (usize, Vec<(i32, i32)>) {
                let mut any = || match n % 4 {
                    0 => (1 + random(FLAT_CONTEXTS - 1), random(9).min(1)),
                    1 => (1 + random(ZERO_CONTEXTS - 1), random(3).min(1)),
                    _ => {
                        let class = random(CLASSES);
                        let spread = 4 << (class / 64).min(14);
                        (class, if random(200) == 0 { random(65536) } else { random(spread) })
                    }
                };
                let first = if n.is_multiple_of(7) { STRIPS - 1 } else { 0 };
                (first, (first..STRIPS).map(|_| any()).collect())
            };
            let coded: Vec<_> = (0..steps).map(&mut step).collect();
            for (n, (first, symbols)) in coded.iter().enumerate() {
                for (strip, &(context, value)) in (*first..).zip(symbols) {
                    match n % 4 {
                        0 => encoder.flat(strip, context, value != 0),
                        1 => encoder.zero(strip, context, value != 0),
                        _ => encoder.number(strip, context, value),
                    }
                }
            }
            let mut bytes = vec![7];
            encoder.finish_into(&mut bytes);
            let mut reader = Reader::new(&bytes);
            assert_eq!(reader.take(1).expect("first byte"), [7]);
            let mut block = reader.block(&mut tables).expect("valid block");
            assert!(reader.is_at_end());
            fn decode<const N: usize, T: Lanes<N>>(
                n: usize,
                block: &mut BlockDecoder<'_>,
                tables: &Tables,
                symbols: &[(i32, i32)],
            ) -> [i32; N] {
                let contexts: [i32; N] = from_fn(|i| symbols[i].0);
                let first = STRIPS - N;
                // Samples without flags or that these have coded.
                assert_eq!(block.flat(tables, first, T::splat(0)).into(), [0; N]);
                assert_eq!(block.zero(tables, first, T::splat(0)).into(), [0; N]);
                assert_eq!(block.numbers(tables, first, [KNOWN; N]), [0; N]);
                match n % 4 {
                    0 => block.flat(tables, first, T::from(contexts)).into().map(|unset| 1 + unset),
                    1 => block.zero(tables, first, T::from(contexts)).into().map(|unset| 1 + unset),
                    _ => block.numbers(tables, first, contexts),
                }
            }
            for (n, (first, symbols)) in coded.iter().enumerate() {
                let values: Vec<i32> = symbols.iter().map(|s| s.1).collect();
                if *first == 0 {
                    assert_eq!(decode::<STRIPS, Four>(n, &mut block, &tables, symbols)[..], values);
                } else {
                    assert_eq!(decode::<1, One>(n, &mut block, &tables, symbols)[..], values);
                }
            }
            block.finish().expect("streams end cleanly");
            for cut in [1, 2, bytes.len() / 2, bytes.len() - 1] {
                let mut reader = Reader::new(&bytes[1..cut]);
                assert!(reader.block(&mut tables).is_err());
            }
        }
    }

    #[test]
    fn tables_are_limited() {
        // Contexts with a symbol each that others do not have.
        let mut counts = vec![[0; TOKENS]; CONTEXTS];
        for (c, counts) in counts.iter_mut().enumerate() {
            counts[c % TOKENS] = 100_000;
            counts[(c * 5 + 1) % TOKENS] += 1000;
        }
        let groups = group(&counts);
        assert_eq!(groups.len(), MAX_TABLES);
        let total: u64 = groups.iter().flat_map(|g| g.counts).map(u64::from).sum();
        assert_eq!(total, 101_000 * CONTEXTS as u64);
        assert!(groups.windows(2).all(|g| g[0].first < g[1].first));
    }
}

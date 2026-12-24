//! Predictor models and their file formats.
//!
//! * Family TZ1 (files `TZM1`): the network, the head scale and the priors of
//!   the entropy coder.
//! * Family TZ2 (files `TZM2`): the network, the scale of each output and the
//!   directions its output layer may be moved in to suit a tile; its
//!   containers carry the statistics of the entropy coder.

use std::sync::Arc;

use sha2::{Digest, Sha256};
use tomoz_entropy::PROB_ONE;
use tomoz_nn::{Layer, Network, Shifts};

use crate::Error;

/// Number of contexts of the residual token model.
pub const TOKEN_CONTEXTS: usize = 20;
/// Number of residual tokens.
pub const TOKENS: usize = 16;
/// Number of contexts of the sign model.
pub const SIGN_CONTEXTS: usize = 68;
/// Number of contexts of the flat-region flag.
pub const FLAT_CONTEXTS: usize = 4;

/// Network inputs of the 2-D model (TZ1).
pub const INPUTS_2D: usize = 12;
/// Network inputs of the 3-D model (TZ1).
pub const INPUTS_3D: usize = 30;
/// Network outputs of both models (TZ1).
pub const OUTPUTS: usize = 6;

/// Network inputs of both models of the family TZ2.
pub(crate) const TZ2_INPUTS: usize = tomoz_nn::INPUTS;
/// Network outputs of both models of the family TZ2.
pub(crate) const TZ2_OUTPUTS: usize = tomoz_nn::OUTPUTS;

const MAGIC: &[u8; 4] = b"TZM1";
const MAGIC_TZ2: &[u8; 4] = b"TZM2";
const MAX_NAME: usize = 64;
/// Most directions a TZ2 model may have.
const MAX_DIRECTIONS: usize = 31;
/// Largest magnitude of the biases of a TZ2 model and of what moves them.
const MAX_BIAS: u32 = 1 << 28;

/// Generation of a model: the neighbours its network sees, what its outputs
/// mean and the containers it codes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Family {
    /// Models of `TMZ1` and `TMZ2` containers.
    Tz1,
    /// Models of `TMZ3` containers. Their networks also see the prediction
    /// errors of the neighbours.
    Tz2,
}

/// Which neighbourhood a model predicts from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ModelKind {
    /// Rows above in the current slice only.
    TwoD,
    /// Rows above and the two previous slices.
    ThreeD,
}

impl ModelKind {
    /// Number of network inputs (TZ1).
    #[must_use]
    pub fn inputs(self) -> usize {
        match self {
            Self::TwoD => INPUTS_2D,
            Self::ThreeD => INPUTS_3D,
        }
    }

    fn code(self) -> u8 {
        match self {
            Self::TwoD => 2,
            Self::ThreeD => 3,
        }
    }

    fn from_code(code: u8) -> Result<Self, Error> {
        match code {
            2 => Ok(Self::TwoD),
            3 => Ok(Self::ThreeD),
            _ => Err(Error::Model("unknown model kind".into())),
        }
    }
}

/// Content identifier of a model: the first 16 bytes of the SHA-256 of its
/// file. Bitstreams name their models by identifier.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ModelId(pub [u8; 16]);

impl std::fmt::Debug for ModelId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for b in &self.0 {
            write!(f, "{b:02x}")?;
        }
        Ok(())
    }
}

impl std::fmt::Display for ModelId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(self, f)
    }
}

/// Initial state of the adaptive entropy models.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Priors {
    /// Cumulative frequencies of the residual tokens per context, in units of
    /// 2<sup>-15</sup>; `token[c][0] == 0`.
    pub token: [[u16; TOKENS]; TOKEN_CONTEXTS],
    /// Probability of a positive sign (bit zero) per context.
    pub sign: [u16; SIGN_CONTEXTS],
    /// Probability that a flat-region sample does not equal its left
    /// neighbour (bit zero means "equal"), per context.
    pub flat: [u16; FLAT_CONTEXTS],
}

impl Default for Priors {
    fn default() -> Self {
        let mut token = [[0u16; TOKENS]; TOKEN_CONTEXTS];
        for row in &mut token {
            for (i, v) in row.iter_mut().enumerate() {
                *v = (i as u32 * PROB_ONE / TOKENS as u32) as u16;
            }
        }
        let half = (PROB_ONE / 2) as u16;
        Self { token, sign: [half; SIGN_CONTEXTS], flat: [half; FLAT_CONTEXTS] }
    }
}

/// Directions that the output layer of a TZ2 network may be moved in: the
/// ones that the layers best for different volumes differ in. An encoder
/// chooses a point, a coordinate per direction, for every tile. The points of
/// most volumes have coordinates below 32 in magnitude.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Directions {
    /// The sums of the moves are divided by two to this power (up to 15).
    pub shift: u8,
    /// What a unit of every coordinate adds to the weights, output by output,
    /// and to the biases.
    pub moves: Vec<(Vec<i8>, [i32; TZ2_OUTPUTS])>,
}

impl Directions {
    /// `layer` moved to `point`: to each weight and bias it adds the products
    /// of the coordinates and their moves, divided by `2^shift` and rounded.
    /// Weights stay within `-127..=127`.
    pub(crate) fn moved(&self, layer: &Layer, point: &[i8]) -> Layer {
        let mut weights = vec![0i32; layer.weights.len()];
        let mut bias = [0i64; TZ2_OUTPUTS];
        for ((of_weights, of_bias), &p) in self.moves.iter().zip(point) {
            weights.iter_mut().zip(of_weights).for_each(|(sum, &m)| *sum += i32::from(p) * i32::from(m));
            bias.iter_mut().zip(of_bias).for_each(|(sum, &m)| *sum += i64::from(p) * i64::from(m));
        }
        let rounding = (1 << self.shift) >> 1;
        let mut layer = layer.clone();
        for (w, sum) in layer.weights.iter_mut().zip(weights) {
            *w = (i32::from(*w) + ((sum + rounding) >> self.shift)).clamp(-127, 127) as i8;
        }
        for (b, sum) in layer.bias.iter_mut().zip(bias) {
            // Less than 2^28 + 32 · 128 · 2^28 in magnitude before the clamp.
            let moved = i64::from(*b) + ((sum + i64::from(rounding)) >> self.shift);
            *b = moved.clamp(-i64::from(MAX_BIAS), i64::from(MAX_BIAS)) as i32;
        }
        layer
    }

    /// Reads the directions of a layer of `weights` weights.
    fn parse(bytes: &[u8], weights: usize) -> Result<Self, &'static str> {
        let (&[count, shift], mut rest) = bytes.split_first_chunk::<2>().ok_or("truncated directions")?;
        let size = weights + 4 * TZ2_OUTPUTS;
        if usize::from(count) > MAX_DIRECTIONS || shift > 15 {
            return Err("directions out of range");
        }
        if rest.len() != usize::from(count) * size {
            return Err("wrong length of the directions");
        }
        let mut moves = Vec::with_capacity(usize::from(count));
        while let Some((direction, after)) = rest.split_at_checked(size).filter(|(d, _)| !d.is_empty()) {
            let (of_weights, of_bias) = direction.split_at(weights);
            let bias = std::array::from_fn(|k| {
                let b = &of_bias[4 * k..4 * k + 4];
                i32::from_le_bytes([b[0], b[1], b[2], b[3]])
            });
            if bias.iter().any(|b| b.unsigned_abs() > MAX_BIAS) {
                return Err("move of a bias out of range");
            }
            moves.push((of_weights.iter().map(|&b| b.cast_signed()).collect(), bias));
            rest = after;
        }
        Ok(Self { shift, moves })
    }

    fn write(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&[self.moves.len() as u8, self.shift]);
        for (weights, bias) in &self.moves {
            out.extend(weights.iter().map(|w| w.cast_unsigned()));
            bias.iter().for_each(|b| out.extend_from_slice(&b.to_le_bytes()));
        }
    }
}

/// How the outputs of the network are read.
#[derive(Clone, Debug)]
enum Head {
    Tz1 { out_shift: u8, priors: Box<Priors> },
    Tz2 { shifts: Shifts, directions: Arc<Directions> },
}

/// A validated predictor model.
#[derive(Clone, Debug)]
pub struct Model {
    id: ModelId,
    kind: ModelKind,
    name: String,
    network: Network,
    head: Head,
    bytes: Arc<[u8]>,
}

/// Name of a model, preceded by its length, and what follows it.
fn read_name(bytes: &[u8]) -> Result<(String, &[u8]), Error> {
    let name = |bytes: &[u8]| -> Option<(String, usize)> {
        let len = usize::from(*bytes.first()?);
        let name = std::str::from_utf8(bytes.get(1..1 + len)?).ok()?;
        (len <= MAX_NAME).then(|| (name.to_owned(), 1 + len))
    };
    let (name, used) = name(bytes).ok_or_else(|| Error::Model("invalid model name".into()))?;
    Ok((name, &bytes[used..]))
}

fn write_name(out: &mut Vec<u8>, name: &str) -> Result<(), Error> {
    if name.len() > MAX_NAME {
        return Err(Error::Model("model name longer than 64 bytes".into()));
    }
    out.push(name.len() as u8);
    out.extend_from_slice(name.as_bytes());
    Ok(())
}

impl Model {
    /// Builds a TZ1 model from its parts.
    ///
    /// # Errors
    ///
    /// [`Error::Model`] if the network does not have the inputs and outputs of
    /// `kind`, the head shift is out of range or the priors are invalid.
    pub fn new(kind: ModelKind, name: &str, out_shift: u8, network: &Network, priors: &Priors) -> Result<Self, Error> {
        let bytes = encode(kind, name, out_shift, network, priors)?;
        Self::from_bytes(&bytes)
    }

    /// Builds a TZ2 model from its parts: a network of 32 inputs and 8
    /// outputs, the right shift (left if negative, `-15..=24`) that takes
    /// each output to head units, and the directions its output layer may be
    /// moved in.
    ///
    /// # Errors
    ///
    /// [`Error::Model`] if the network or the directions have another shape or
    /// a number is out of range.
    pub fn new_tz2(
        kind: ModelKind,
        name: &str,
        shifts: [i8; 8],
        network: &Network,
        directions: &Directions,
    ) -> Result<Self, Error> {
        let mut bytes = MAGIC_TZ2.to_vec();
        bytes.push(kind.code());
        bytes.extend(shifts.map(|s| s as u8));
        write_name(&mut bytes, name)?;
        bytes.extend_from_slice(&network.to_bytes());
        directions.write(&mut bytes);
        Self::from_bytes(&bytes)
    }

    /// Decodes and validates a model file (`TZM1` or `TZM2`).
    ///
    /// # Errors
    ///
    /// [`Error::Model`] for malformed or inconsistent files.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        let bad = |what: &str| Error::Model(what.to_owned());
        let (kind, name, network, head) = match bytes.split_first_chunk::<4>() {
            Some((MAGIC, rest)) => Self::parse_tz1(rest)?,
            Some((MAGIC_TZ2, rest)) => Self::parse_tz2(rest)?,
            _ => return Err(bad("not a Tomoz model")),
        };
        let digest = Sha256::digest(bytes);
        let mut id = [0u8; 16];
        id.copy_from_slice(&digest[..16]);
        Ok(Self { id: ModelId(id), kind, name, network, head, bytes: bytes.into() })
    }

    fn parse_tz1(bytes: &[u8]) -> Result<(ModelKind, String, Network, Head), Error> {
        let bad = |what: &str| Error::Model(what.to_owned());
        let Some((&[kind, out_shift, f0, f1], rest)) = bytes.split_first_chunk::<4>() else {
            return Err(bad("truncated model"));
        };
        let kind = ModelKind::from_code(kind)?;
        if !(1..=30).contains(&out_shift) {
            return Err(bad("head shift out of range"));
        }
        if f0 != 0 || f1 != 0 {
            return Err(bad("unknown model flags"));
        }
        let (name, rest) = read_name(rest)?;
        let (network, used) = Network::from_bytes(rest).map_err(|e| Error::Model(e.to_string()))?;
        if network.inputs() != kind.inputs() || network.outputs() != OUTPUTS || network.has_skip() {
            return Err(bad("network shape does not match the model kind"));
        }
        let mut r = &rest[used..];
        let mut next = || -> Result<u16, Error> {
            let (v, rest) = r.split_first_chunk::<2>().ok_or_else(|| bad("truncated priors"))?;
            r = rest;
            Ok(u16::from_le_bytes(*v))
        };
        let mut priors = Box::<Priors>::default();
        for row in &mut priors.token {
            for v in row.iter_mut() {
                *v = next()?;
            }
        }
        for v in &mut priors.sign {
            *v = next()?;
        }
        for v in &mut priors.flat {
            *v = next()?;
        }
        if !r.is_empty() {
            return Err(bad("trailing bytes after the priors"));
        }
        validate_priors(&priors).map_err(bad)?;
        Ok((kind, name, network, Head::Tz1 { out_shift, priors }))
    }

    fn parse_tz2(bytes: &[u8]) -> Result<(ModelKind, String, Network, Head), Error> {
        let bad = |what: &str| Error::Model(what.to_owned());
        let (&kind, rest) = bytes.split_first().ok_or_else(|| bad("truncated model"))?;
        let kind = ModelKind::from_code(kind)?;
        let (shifts, rest) = rest.split_first_chunk::<TZ2_OUTPUTS>().ok_or_else(|| bad("truncated model"))?;
        let shifts = Shifts::new(shifts.map(|s| s as i8)).ok_or_else(|| bad("output shift out of range"))?;
        let (name, rest) = read_name(rest)?;
        let (network, used) = Network::from_bytes(rest).map_err(|e| Error::Model(e.to_string()))?;
        if network.inputs() != TZ2_INPUTS || network.outputs() != TZ2_OUTPUTS {
            return Err(bad("network shape does not match the model family"));
        }
        let output = &network.layers()[network.layers().len() - 1];
        if output.bias.iter().any(|b| b.unsigned_abs() > MAX_BIAS) {
            return Err(bad("bias of the output layer out of range"));
        }
        let directions = Arc::new(Directions::parse(&rest[used..], output.weights.len()).map_err(bad)?);
        Ok((kind, name, network, Head::Tz2 { shifts, directions }))
    }

    /// Content identifier.
    #[must_use]
    pub fn id(&self) -> ModelId {
        self.id
    }

    /// Neighbourhood of the model.
    #[must_use]
    pub fn kind(&self) -> ModelKind {
        self.kind
    }

    /// Human-readable name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Generation of the model.
    #[must_use]
    pub fn family(&self) -> Family {
        match self.head {
            Head::Tz1 { .. } => Family::Tz1,
            Head::Tz2 { .. } => Family::Tz2,
        }
    }

    /// Shift that converts the outputs of a TZ1 network to head units. TZ2
    /// models have one per output; this is 0 for them.
    #[must_use]
    pub fn out_shift(&self) -> u8 {
        match self.head {
            Head::Tz1 { out_shift, .. } => out_shift,
            Head::Tz2 { .. } => 0,
        }
    }

    /// Shifts and directions of a TZ2 model.
    pub(crate) fn tz2_head(&self) -> Option<(&Shifts, &Arc<Directions>)> {
        match &self.head {
            Head::Tz1 { .. } => None,
            Head::Tz2 { shifts, directions } => Some((shifts, directions)),
        }
    }

    /// The network.
    #[must_use]
    pub fn network(&self) -> &Network {
        &self.network
    }

    /// Initial state of the adaptive entropy coder of `TMZ1`. TZ2 models do
    /// not have one; theirs are the uniform defaults.
    #[must_use]
    pub fn priors(&self) -> &Priors {
        static UNIFORM: std::sync::OnceLock<Priors> = std::sync::OnceLock::new();
        match &self.head {
            Head::Tz1 { priors, .. } => priors,
            Head::Tz2 { .. } => UNIFORM.get_or_init(Priors::default),
        }
    }

    /// The model file.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

fn validate_priors(p: &Priors) -> Result<(), &'static str> {
    for row in &p.token {
        if row[0] != 0 || row.windows(2).any(|w| w[0] > w[1]) || u32::from(row[TOKENS - 1]) > PROB_ONE {
            return Err("token priors are not a cumulative distribution");
        }
    }
    let valid = |v: u16| v >= 1 && u32::from(v) < PROB_ONE;
    if !p.sign.iter().chain(&p.flat).copied().all(valid) {
        return Err("binary priors out of range");
    }
    Ok(())
}

fn encode(kind: ModelKind, name: &str, out_shift: u8, network: &Network, priors: &Priors) -> Result<Vec<u8>, Error> {
    let mut out = MAGIC.to_vec();
    out.extend_from_slice(&[kind.code(), out_shift, 0, 0]);
    write_name(&mut out, name)?;
    out.extend_from_slice(&network.to_bytes());
    for v in priors.token.iter().flatten().chain(&priors.sign).chain(&priors.flat) {
        out.extend_from_slice(&v.to_le_bytes());
    }
    Ok(out)
}

/// Built-in predictor profiles trading speed against compression ratio.
///
/// The neural profiles (`Fast`, `Balanced`, `Max`) write `TMZ3` (version 3)
/// containers by default since Tomoz 0.6, with models of the TZ2 family; with
/// `FormatVersion::V2` or `FormatVersion::V1` they write what earlier versions
/// read, with models of the TZ1 family. `Turbo` always writes `TMZ2`: it uses an
/// analytical 3-D gradient-blended predictor for maximum CPU throughput.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Profile {
    /// Analytical 3-D gradient-blended predictor + 4-way rANS (`TMZ2`):
    /// ultra-fast decode and encode (150–400 MB/s on 4 cores) with zero neural
    /// model overhead while still beating 2-D medical standards on volumes.
    Turbo,
    /// Lightweight neural predictor for high CPU throughput while still
    /// beating JPEG-XL e9 on volumes.
    Fast,
    /// Default predictor (`48×48` MLP).
    #[default]
    Balanced,
    /// Higher-capacity predictor trained with expanded 2-D sampling and
    /// multi-spacing thick-slice augmentation for maximum compression.
    Max,
}

impl Profile {
    /// All built-in neural predictor profiles in ascending order of model capacity.
    pub const ALL: [Self; 3] = [Self::Fast, Self::Balanced, Self::Max];

    /// Every built-in profile including `Turbo`.
    pub const ALL_WITH_TURBO: [Self; 4] = [Self::Turbo, Self::Fast, Self::Balanced, Self::Max];

    /// Canonical lowercase name (`"turbo"`, `"fast"`, `"balanced"`, `"max"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Turbo => "turbo",
            Self::Fast => "fast",
            Self::Balanced => "balanced",
            Self::Max => "max",
        }
    }

    /// Whether this profile uses the analytical `TMZ2` turbo predictor.
    #[must_use]
    pub const fn is_turbo(self) -> bool {
        matches!(self, Self::Turbo)
    }
}

impl std::fmt::Display for Profile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for Profile {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "turbo" | "ultra" => Ok(Self::Turbo),
            "fast" => Ok(Self::Fast),
            "balanced" | "default" => Ok(Self::Balanced),
            "max" | "best" => Ok(Self::Max),
            _ => Err(Error::Model(format!("unknown profile {s:?} (expected turbo, fast, balanced or max)"))),
        }
    }
}

/// The pair of models a volume is coded with.
#[derive(Clone, Debug)]
pub struct ModelSet {
    /// Model for the first slice of every tile and for 2-D images.
    pub two_d: Model,
    /// Model for the other slices.
    pub three_d: Model,
}

/// Resolves model identifiers found in bitstreams.
pub trait ModelRegistry: Sync {
    /// The model with identifier `id`, if known.
    fn get(&self, id: &ModelId) -> Option<Model>;
}

impl ModelRegistry for Vec<Model> {
    fn get(&self, id: &ModelId) -> Option<Model> {
        self.iter().find(|m| m.id() == *id).cloned()
    }
}

impl ModelRegistry for ModelSet {
    fn get(&self, id: &ModelId) -> Option<Model> {
        [&self.two_d, &self.three_d].into_iter().find(|m| m.id() == *id).cloned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(directions: &Directions) -> Result<Model, Error> {
        let network = ModelSet::untrained().three_d.network().clone();
        Model::new_tz2(ModelKind::ThreeD, "test", [3; 8], &network, directions)
    }

    fn directions(count: usize) -> Directions {
        let weights = ModelSet::untrained().three_d.network().layers()[1].weights.len();
        let moves = |k: usize| ((0..weights).map(|i| (i * 7 + k * 31) as i8).collect(), [k as i32 * 1000 - 9; 8]);
        Directions { shift: 5, moves: (0..count).map(moves).collect() }
    }

    #[test]
    fn directions_are_part_of_the_file() {
        for count in [0, 1, MAX_DIRECTIONS] {
            let written = directions(count);
            let model = model(&written).expect("valid model");
            assert_eq!(**model.tz2_head().expect("a TZ2 model").1, written);
            // Every byte counts.
            for len in 0..model.bytes().len() {
                assert!(Model::from_bytes(&model.bytes()[..len]).is_err(), "{len} bytes");
            }
            assert!(Model::from_bytes(&[model.bytes(), &[0]].concat()).is_err());
        }
        assert!(model(&directions(MAX_DIRECTIONS + 1)).is_err());
        assert!(model(&Directions { shift: 16, ..directions(1) }).is_err());
        let mut far = directions(2);
        far.moves[1].1[3] = i32::MIN;
        assert!(model(&far).is_err());
    }

    #[test]
    fn moves_add_up() {
        let directions = directions(3);
        let network = ModelSet::untrained().three_d.network().clone();
        let layer = network.layers()[1].clone();
        assert_eq!(directions.moved(&layer, &[]), layer);
        let point = [-128, 127, 3];
        let moved = directions.moved(&layer, &point);
        let sum = |of: &dyn Fn(usize) -> i64| -> i64 {
            let sum: i64 = (0..3).map(|k| i64::from(point[k]) * of(k)).sum();
            (sum + 16).div_euclid(32)
        };
        for (i, (&w, &before)) in moved.weights.iter().zip(&layer.weights).enumerate() {
            let want = i64::from(before) + sum(&|k| directions.moves[k].0[i].into());
            assert_eq!(i64::from(w), want.clamp(-127, 127));
        }
        assert_eq!(i64::from(moved.bias[5]), i64::from(layer.bias[5]) + sum(&|k| directions.moves[k].1[5].into()));
        // Not even the furthest points overflow.
        let mut far = directions;
        far.moves.iter_mut().for_each(|m| m.1 = [-(MAX_BIAS as i32); 8]);
        far.shift = 0;
        assert!(network.with_output(far.moved(&layer, &[-128; 3])).is_ok());
    }
}

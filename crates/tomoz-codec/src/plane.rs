//! What the tiles of a plane of samples have in common: the mapping of its
//! values and the tile coder of its container version.

use crate::container::FormatVersion;
use crate::model::{ModelKind, ModelSet};
use crate::source::{EncodedTile, InMemory, TileSource, crc_of_samples};
use crate::tile::TileGeom;
use crate::tile_v2::{self, Predictor};
use crate::v3::{self, Evaluators};
use crate::volume::{Mapping, Sample};
use crate::{Error, tile};

/// Tile coder of a container version.
#[derive(Debug)]
enum Coder {
    V1(ModelSet),
    /// Without models it predicts analytically.
    V2 {
        models: Option<ModelSet>,
        /// Whether it codes like Tomoz 0.5 or like 0.4.
        enhanced: bool,
    },
    V3(Evaluators),
}

/// Codes and decodes the tiles of a plane.
#[derive(Debug)]
pub(crate) struct Plane {
    pub mapping: Mapping,
    /// Mapped values by sample value, for packed mappings.
    rank: Option<Vec<i32>>,
    coder: Coder,
}

impl Plane {
    /// `models` are those of the container (none for [`Predictor::Turbo`]).
    pub(crate) fn new(
        mapping: Mapping,
        version: FormatVersion,
        models: Option<&ModelSet>,
        enhanced: bool,
    ) -> Result<Self, Error> {
        if let Some(m) = models {
            if m.two_d.kind() != ModelKind::TwoD || m.three_d.kind() != ModelKind::ThreeD {
                return Err(Error::Corrupt("model kinds do not match their roles"));
            }
            if m.family() != Some(version.family()) {
                return Err(Error::Corrupt("models of another generation than the container"));
            }
        }
        let coder = match (version, models) {
            (FormatVersion::V1, Some(models)) => Coder::V1(models.clone()),
            (FormatVersion::V2, models) => Coder::V2 { models: models.cloned(), enhanced },
            (FormatVersion::V3, Some(models)) => Coder::V3(Evaluators::new(models)?),
            _ => return Err(Error::Corrupt("missing models")),
        };
        Ok(Self { rank: mapping.rank_table(), mapping, coder })
    }

    /// Codes a tile of a volume held in memory, whose slices have
    /// `vol_height` rows.
    pub(crate) fn encode_in_memory<S: Sample>(
        &self,
        samples: &[S],
        vol_height: usize,
        geom: TileGeom,
    ) -> Result<EncodedTile, Error> {
        let mut source = InMemory::new(samples, vol_height, geom);
        let Coder::V1(models) = &self.coder else { return self.encode(&mut source, geom) };
        let (offset, max) = (self.mapping.offset, i64::from(self.mapping.max_mapped));
        let rank = self.rank.as_deref();
        let stream = tile::encode(samples, vol_height, geom.width, geom, offset, rank, models, max)?;
        let mut samples_crc = 0;
        for z in 0..geom.depth {
            samples_crc = crc_of_samples(samples_crc, source.slice(z)?);
        }
        Ok(EncodedTile { stream, samples_crc })
    }

    /// Codes a tile, asking `source` for one slice at a time (not `TMZ1`,
    /// whose tiles are coded in memory).
    pub(crate) fn encode<S: Sample>(
        &self,
        source: &mut impl TileSource<S>,
        geom: TileGeom,
    ) -> Result<EncodedTile, Error> {
        let (offset, max, rank) = (self.mapping.offset, self.mapping.max_mapped, self.rank.as_deref());
        match &self.coder {
            Coder::V1(_) => Err(Error::Unsupported("coding TMZ1 slice by slice".into())),
            Coder::V2 { models, enhanced } => {
                let predictor = if models.is_some() { Predictor::Neural } else { Predictor::Turbo };
                tile_v2::encode(source, geom, offset, rank, predictor, models.as_ref(), i64::from(max), *enhanced)
            }
            Coder::V3(evaluators) => v3::encode(source, geom, v3::Values { offset, rank, max }, evaluators),
        }
    }

    /// Decodes a tile and delivers every row `(z, y, mapped values)`.
    pub(crate) fn decode(
        &self,
        stream: &[u8],
        geom: TileGeom,
        row_sink: impl FnMut(usize, usize, &[u16]),
    ) -> Result<(), Error> {
        let max = self.mapping.max_mapped;
        match &self.coder {
            Coder::V1(models) => tile::decode_rows_with(stream, geom, models, i64::from(max), row_sink),
            Coder::V2 { models, enhanced } => {
                let predictor = if models.is_some() { Predictor::Neural } else { Predictor::Turbo };
                let models = models.as_ref();
                tile_v2::decode_rows_with(stream, geom, predictor, models, i64::from(max), *enhanced, row_sink)
            }
            Coder::V3(evaluators) => v3::decode_rows_with(stream, geom, evaluators, max, row_sink),
        }
    }
}

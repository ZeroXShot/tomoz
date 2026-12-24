//! Tile coder of `TMZ3` containers.
//!
//! * [`context`]: what surrounds a sample, the inputs of the network and the
//!   prediction that comes out of it.
//! * [`entropy`]: how samples become bytes given their predictions.
//! * [`tile`]: both together, for encoding and decoding.
//! * [`fit`]: how an encoder adapts the network to a tile.

mod context;
mod entropy;
mod fit;
mod lanes;
mod tile;

use std::sync::Arc;

use tomoz_nn::{Network, Shifts};

use crate::Error;
use crate::model::{Directions, Model, ModelKind, ModelSet};

pub(crate) use tile::{Values, decode_rows_with, encode, trace};

/// The network of a TZ2 model and how its outputs are read.
#[derive(Clone, Debug)]
pub(crate) struct Evaluator {
    network: Network,
    shifts: Shifts,
    directions: Arc<Directions>,
}

impl Evaluator {
    fn new(model: &Model, kind: ModelKind) -> Result<Self, Error> {
        match model.tz2_head() {
            Some((&shifts, directions)) if model.kind() == kind => {
                Ok(Self { network: model.network().clone(), shifts, directions: Arc::clone(directions) })
            }
            _ => Err(Error::Model(format!("{} does not fit its role in a TMZ3 container", model.name()))),
        }
    }

    /// The output layer of the network moved to `point`; missing coordinates
    /// are zero.
    fn at(&self, point: &[i8]) -> Result<Self, Error> {
        if point.is_empty() {
            return Ok(self.clone());
        }
        if point.len() > self.directions.moves.len() {
            return Err(Error::Corrupt("more coordinates than directions of a model"));
        }
        let output = self.network.layers().last().expect("networks have layers");
        let network = self.network.with_output(self.directions.moved(output, point));
        Ok(Self { network: network.map_err(|e| Error::Model(e.to_string()))?, ..self.clone() })
    }
}

/// What the tiles of a plane are predicted with.
#[derive(Clone, Debug)]
pub(crate) struct Evaluators {
    /// For the first slice of every tile.
    two_d: Evaluator,
    /// For the others.
    three_d: Evaluator,
}

impl Evaluators {
    pub(crate) fn new(models: &ModelSet) -> Result<Self, Error> {
        Ok(Self {
            two_d: Evaluator::new(&models.two_d, ModelKind::TwoD)?,
            three_d: Evaluator::new(&models.three_d, ModelKind::ThreeD)?,
        })
    }

    /// Both networks moved to the points of a tile.
    fn at(&self, [two_d, three_d]: [&[i8]; 2]) -> Result<Self, Error> {
        Ok(Self { two_d: self.two_d.at(two_d)?, three_d: self.three_d.at(three_d)? })
    }

    fn of_slice(&self, z: usize) -> &Evaluator {
        if z == 0 { &self.two_d } else { &self.three_d }
    }
}

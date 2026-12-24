# 0007 — Encoders adapt the network to each tile

## Context

One network predicts every volume of a profile, whatever the scanner, the
reconstruction or the noise. Networks trained for a single volume compress it
better, but a larger network is paid by every decoder for every sample, and
sending one costs thousands of bytes per tile.

## Decision

The best output layers for different volumes differ mostly in a few directions.
Each TZ2 model carries 16 of them, learned together with the network and with
one point per training volume. The encoder looks for the point that codes some
patches of the tile in the fewest bits (Gauss–Newton steps on the code length)
and stores it, a byte per coordinate. Both sides move the output layer to that
point once per tile, with integers, and then run the usual network.

The search uses floating point, but it only decides what to write: a decoder never
repeats it. It is still the same on every platform (additions, multiplications,
divisions and square roots in a fixed order, without fused operations or library
functions), so that equal inputs give equal containers. The origin is always among
the candidates, and tiles too small to pay for the search stay there.

## Alternatives

- *Larger networks*: the same gain costs much more time on both sides.
- *A network per modality*: gains less, since most of the variation is within
  modalities, and the caller has to say which one it is.
- *Adapting while decoding*, as some codecs do: no bytes to send, but decoders
  would have to train as well, for every sample. Not tried.
- *Moving hidden layers too*: did not improve on the output layer alone.

## Consequences

- Decoding costs nothing more per sample.
- Models are larger, because of the directions.
- Encoding does some more work per tile, which `docs/evaluation.md` includes.
- Training needs the points of the volumes; some crops are coded at the origin,
  so that the network is also good without a point.

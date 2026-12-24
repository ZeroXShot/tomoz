"""Model family TZ2, the predictors of ``TMZ3`` containers.

* :mod:`.context` is the reference definition, in integers, of everything the
  codec computes before the entropy coder;
* :mod:`.network` holds the trainable network, its loss and its quantisation;
* :mod:`.train` draws crops from volumes and trains on them;
* :mod:`.export` reads and writes model files.
"""

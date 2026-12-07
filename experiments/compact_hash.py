from functools import partial

import torch

from ._hash_fit import prepare_submissions
from ._hash_model import HashClassifier
from ._training import Trial

TRIAL = Trial(
    "Compact spherical hash grid",
    HashClassifier,
    train_steps=150_000,
    batch_size=4096,
    eval_every=2500,
    log_every=250,
    prediction_batch_size=16_384,
    optimizer=partial(torch.optim.Adam, fused=True),
    bfloat16=True,
    decay_start=25_000,
    prepare_submissions=prepare_submissions,
)

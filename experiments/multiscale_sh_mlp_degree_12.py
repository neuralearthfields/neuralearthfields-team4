from ._models import MultiscaleEncoder, mlp
from ._training import Trial

SEED = 0


def build_model():
    encoder = MultiscaleEncoder(
        max_degree=12, scales_km=(5, 20, 80, 320), pairs_per_scale=32, seed=SEED
    )
    return mlp(encoder, widths=(992, 496, 992))


TRIAL = Trial(
    "Spherical harmonics (degree 12) + Fourier + MLP",
    build_model,
    train_steps=20_000,
    learning_rate=5e-3,
    seed=SEED,
)

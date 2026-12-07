from ._models import SphericalHarmonics, mlp
from ._training import Trial


def build_model():
    return mlp(SphericalHarmonics(24), widths=(992, 496, 992))


TRIAL = Trial(
    "Spherical harmonics (degree 24) + MLP",
    build_model,
    train_steps=20_000,
    learning_rate=5e-3,
)

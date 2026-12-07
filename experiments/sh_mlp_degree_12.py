from ._models import SphericalHarmonics, mlp
from ._training import Trial


def build_model():
    return mlp(SphericalHarmonics(12), widths=(992, 496, 992))


TRIAL = Trial("Spherical harmonics (degree 12) + MLP", build_model)

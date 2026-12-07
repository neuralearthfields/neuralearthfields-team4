from ._models import Wrap, mlp
from ._training import Trial


def build_model():
    return mlp(Wrap(), widths=(992, 496, 992))


TRIAL = Trial("Wrap + MLP", build_model, prediction_batch_size=2**18)

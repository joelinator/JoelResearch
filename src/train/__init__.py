from .loss import (
    GAMMA_FINAL,
    LAMBDA_FINAL,
    gamma_schedule,
    lambda_schedule,
    length_loss,
    length_weighted_peptide_loss,
    loss_weights,
    mass_loss_hubert,
    mass_loss_hubert_cum,
    peptide_loss,
)
from .factory import build_models
from .utils import length_noiser
from .io import (
    TrainingRunLogger,
    build_checkpoint_payload,
    copy_history,
    empty_history,
    ensure_checkpoint,
    load_checkpoint,
    load_models_from_checkpoint,
)
from .train import training_loop

__all__ = [
    "EMACallback",
    "GAMMA_FINAL",
    "LAMBDA_FINAL",
    "TrainingRunLogger",
    "build_checkpoint_payload",
    "build_models",
    "copy_history",
    "empty_history",
    "ensure_checkpoint",
    "gamma_schedule",
    "lambda_schedule",
    "length_loss",
    "load_checkpoint",
    "load_models_from_checkpoint",
    "loss_weights",
    "mass_loss_hubert",
    "mass_loss_hubert_cum",
    "peptide_loss",
    "training_loop",
    "length_noiser",
]


def __getattr__(name: str):
    if name == "EMACallback":
        from .callbacks import EMACallback

        return EMACallback
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

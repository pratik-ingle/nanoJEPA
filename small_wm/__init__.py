"""A small latent world model (a 4-layer convolutional encoder, an MLP predictor, SIGReg) for the Grid9 benchmark."""

from .model import SmallWorldModel, count_parameters

__all__ = ["SmallWorldModel", "count_parameters"]

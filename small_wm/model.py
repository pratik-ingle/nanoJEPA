"""A small latent world model: a 4-layer convolutional encoder and an MLP predictor.

    frame (3, 72, 72) -> 4 convolutions of stride 2 -> MLP -> z (64 numbers)
    (z, action)       -> MLP                                 -> the next z

There is no stop-gradient, no EMA copy and no decoder. Hidden layers are Linear - BatchNorm - ReLU and
every output layer is a plain Linear, so nothing but the regularizer (SIGReg) holds the latent's scale
and rank. With a predictor of 1,024 hidden units the model has 4.0M parameters.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(c_in, c_out, kernel_size=4, stride=2, padding=1, bias=False),
                         nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


def mlp(sizes: list[int]) -> nn.Sequential:
    """Linear - BatchNorm - ReLU for every hidden layer, then one plain Linear."""
    layers: list[nn.Module] = []
    for a, b in zip(sizes[:-2], sizes[1:-1]):
        layers += [nn.Linear(a, b, bias=False), nn.BatchNorm1d(b), nn.ReLU(inplace=True)]
    layers.append(nn.Linear(sizes[-2], sizes[-1]))
    return nn.Sequential(*layers)


class SmallWorldModel(nn.Module):
    """Args:
        latent: size of z.
        enc_hidden: hidden units of the encoder's MLP.
        pred_hidden: hidden units of each of the predictor's two hidden layers.
        action_dim: size of an action (Grid9: 2, the move as (d_row, d_col)).
    """

    def __init__(self, latent: int = 64, enc_hidden: int = 512, pred_hidden: int = 1024, action_dim: int = 2):
        super().__init__()
        self.latent_dim, self.action_dim = latent, action_dim
        self.conv = nn.Sequential(conv_block(3, 32), conv_block(32, 64), conv_block(64, 128), conv_block(128, 256))
        self.head = mlp([256 * 4 * 4, enc_hidden, latent])        # 72 x 72 (or 64 x 64) frames end as a 4 x 4 grid
        self.predictor = mlp([latent + action_dim, pred_hidden, pred_hidden, latent])

    def encode(self, frames: Tensor) -> Tensor:
        """frames (N, 3, 72, 72) in [-1, 1] -> z (N, latent)."""
        return self.head(self.conv(frames).flatten(1))

    def predict(self, z: Tensor, action: Tensor) -> Tensor:
        """z (N, latent), action (N, action_dim) -> the predicted next z (N, latent)."""
        return self.predictor(torch.cat([z, action.to(z.dtype)], dim=-1))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())

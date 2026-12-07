"""Count the parameters of Small JEPA and of CleanJepa's LeWM, LpWM and DINO-WM models on Grid9, part by part.

    python scripts/count_parameters.py

Builds each network on the CPU and counts; nothing is trained and nothing is downloaded. The numbers are the
ones in results/model_sizes.json, which also lists the sizes that CleanJepa's own training logs print.

CleanJepa's models are built with the settings of its recipes/train_wm.py at the pinned commit (2fe4e74):
  * LeWM (`--preset lewm`): ViT encoder (224 x 224 frames, patch size 14, width 192, 12 layers, 3 heads), a projector,
    an action embedding, a transformer predictor (6 layers, 16 heads) over 3 frames, a prediction head.
    VICReg WM is the same network with another regularizer.
  * LpWM (`--preset lpwm`): the same layers with a ReLU on the outputs of the projector and of the prediction head
    (no parameters), trained with RDMReg.
  * DINO-WM (`--preset dino-wm`): a frozen DINOv2 ViT-S/14 encoder and a trained transformer predictor over its
    16 x 16 patch tokens (width 384). Only the trained part is built here, with a parameter-free stand-in for
    the encoder; the encoder's size (22,056,576) is that of the published dinov2_vits14 weights.
"""

from __future__ import annotations

import sys
from pathlib import Path

from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cleanjepa import JEPAWorldModel, ViTEncoder  # noqa: E402

from small_wm.model import SmallWorldModel  # noqa: E402

DINOV2_VITS14 = 22_056_576          # parameters in the published dinov2_vits14 weights (frozen in DINO-WM)


def count(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def parts(model: nn.Module) -> dict[str, int]:
    return {name: count(child) for name, child in model.named_children() if count(child)}


class NoEncoder(nn.Module):
    """Stands in for the frozen DINOv2 ViT-S/14 at 224 x 224: the same output width and patch grid, no parameters."""

    embed_dim, grid_size = 384, 224 // 14


def models() -> dict[str, nn.Module]:
    common = dict(action_dim=2, history_size=3, head_mode="direct", relu_out=False, predictor_depth=6, predictor_heads=16,
                  factorized_predictor=False, projector_act="gelu")
    vit = dict(img_size=224, patch_size=14, embed_dim=192, depth=12, heads=3)
    lewm = dict(embed_dim=192, representation="cls", pool=2, use_projector=True)
    return {
        "Small JEPA (predictor 1,024)": SmallWorldModel(latent=64, enc_hidden=512, pred_hidden=1024, action_dim=2),
        "Small JEPA (predictor 512)": SmallWorldModel(latent=64, enc_hidden=512, pred_hidden=512, action_dim=2),
        "LeWM, CleanJepa's recipe": JEPAWorldModel(encoder=ViTEncoder(**vit), **lewm, **common),
        "LpWM, CleanJepa's recipe": JEPAWorldModel(encoder=ViTEncoder(**vit), **lewm, **(common | {"relu_out": True})),
        "DINO-WM, CleanJepa's recipe, trained part": JEPAWorldModel(encoder=NoEncoder(), embed_dim=384, representation="patches",
                                                                    pool=1, use_projector=False, **common),
    }


def main() -> int:
    trained = 0
    for name, model in models().items():
        print(f"{name}: {count(model):,}")
        for part, n in parts(model).items():
            print(f"    {part:<16}{n:>12,}")
        if name.startswith("DINO-WM"):
            trained = count(model)
    print(f"DINO-WM with its frozen encoder: {trained + DINOV2_VITS14:,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

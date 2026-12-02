"""Model construction and checkpoint loading for rebuttal evaluations."""

from collections import OrderedDict
from pathlib import Path

import torch


def parse_model_assignments(values):
    assignments = []
    for value in values:
        if "=" not in value:
            raise ValueError(
                "model must be specified as NAME=CHECKPOINT: {}".format(value)
            )
        name, checkpoint = value.split("=", 1)
        if not name or not checkpoint:
            raise ValueError(
                "model must be specified as NAME=CHECKPOINT: {}".format(value)
            )
        infer_model_kind(name)
        assignments.append((name, checkpoint))
    return assignments


def infer_model_kind(name):
    normalized = name.upper()
    if (
        normalized == "LGS"
        or normalized.startswith("A3S")
        or normalized == "LGS-PA-NS-SPECIALIST"
    ):
        return "lgs-flow"
    if normalized == "A1":
        return "a1-flow"
    if normalized == "A2S":
        return "a2s-flow"
    if normalized == "A4S":
        return "a4s-direct"
    if normalized in ("E5B-UNIFORM", "UNIFORM-HISTORY"):
        return "matched-history-flow"
    if normalized in ("U-AFNO-404M", "AFNO-404M"):
        return "uafno-base"
    if normalized in (
        "U-AFNO",
        "AFNO",
        "U-AFNO-PA-NS-SPECIALIST",
    ):
        return "uafno"
    if normalized in ("CNEXTUNET", "CNEXT"):
        return "cnext"
    if normalized == "DPOT-396M":
        return "dpot-base"
    if normalized == "DPOT":
        return "dpot"
    raise ValueError("unknown model name: {}".format(name))


def _clean_state_dict(checkpoint):
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    cleaned = OrderedDict()
    for key, value in state_dict.items():
        key = key.replace("module._orig_mod.", "").replace("module.", "")
        cleaned[key] = value
    return cleaned


def _load_checkpoint(model, checkpoint_path, strict=True):
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(str(checkpoint_path))
    checkpoint = torch.load(
        str(checkpoint_path), map_location="cpu", weights_only=False
    )
    model.load_state_dict(_clean_state_dict(checkpoint), strict=strict)
    return model


def build_vae(checkpoint_path, device, d_latent=16, strict=True):
    from pygpt_network import PFFT_VAE

    vae = PFFT_VAE(
        base_ch=192, num_heads=3, num_res=3, d_latent=d_latent
    )
    _load_checkpoint(vae, checkpoint_path, strict=strict)
    vae.eval().to(device)
    return vae


def build_model(name, checkpoint_path, device, strict=True):
    from eval_rebuttal.history_methods import MatchedBudgetHistoryLGS
    from pygpt_network import (
        LGS,
        LGS_A1,
        LGS_A2S,
        LGS_A4S,
        LGS_A6_AFNO,
        LGS_A6_CNextUNet,
        LGS_A6_DPOT,
    )

    kind = infer_model_kind(name)
    if kind == "lgs-flow":
        model = LGS(
            embed_dim=768,
            num_heads=12,
            layers=12,
            ff_hidden_dim=2048,
            d_vae=16,
            dropout=0.05,
        )
    elif kind == "a1-flow":
        model = LGS_A1(
            embed_dim=768,
            num_heads=12,
            layers=12,
            ff_hidden_dim=2048,
            d_vae=16,
            dropout=0.05,
        )
    elif kind == "a2s-flow":
        model = LGS_A2S(
            embed_dim=768,
            num_heads=12,
            layers=12,
            ff_hidden_dim=2048,
            d_vae=16,
            dropout=0.05,
        )
    elif kind == "a4s-direct":
        model = LGS_A4S(
            embed_dim=768,
            num_heads=12,
            layers=12,
            ff_hidden_dim=2048,
            d_vae=16,
            dropout=0.05,
        )
    elif kind == "matched-history-flow":
        model = MatchedBudgetHistoryLGS(
            embed_dim=768,
            num_heads=12,
            layers=12,
            ff_hidden_dim=2048,
            d_vae=16,
            dropout=0.05,
        )
    elif kind == "uafno":
        model = LGS_A6_AFNO(
            layers=16,
            embed_dim=1024,
            in_channels=3,
            out_channels=3,
            n_blocks=8,
            modes=64,
            mlp_ratio=4.0,
            act="gelu",
        )
    elif kind == "uafno-base":
        model = LGS_A6_AFNO(
            layers=24,
            embed_dim=1280,
            in_channels=3,
            out_channels=3,
            n_blocks=8,
            modes=64,
            mlp_ratio=4.0,
            act="gelu",
        )
    elif kind == "cnext":
        model = LGS_A6_CNextUNet(
            in_channels=3, out_channels=3, base_channels=192
        )
    elif kind == "dpot":
        model = LGS_A6_DPOT(
            layers=16,
            embed_dim=1024,
            in_channels=3,
            out_channels=3,
            img_size=128,
            patch_size=8,
            n_blocks=4,
            out_layer_dim=64,
            mlp_ratio=4.0,
            modes=64,
            normalize=False,
            act="gelu",
            time_agg="exp_mlp",
        )
    elif kind == "dpot-base":
        model = LGS_A6_DPOT(
            layers=26,
            embed_dim=1280,
            in_channels=3,
            out_channels=3,
            img_size=128,
            patch_size=8,
            n_blocks=4,
            out_layer_dim=64,
            mlp_ratio=4.0,
            modes=64,
            normalize=False,
            act="gelu",
            time_agg="exp_mlp",
        )
    else:
        raise AssertionError("unhandled model kind")

    _load_checkpoint(model, checkpoint_path, strict=strict)
    model.eval().to(device)
    return model

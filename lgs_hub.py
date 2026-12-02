"""Load the released LGS checkpoints (PhyVAE + PFlowFT) and roll them out.

Weights are hosted on the Hugging Face Hub as weights-only safetensors:

    <repo>/phyvae/{model.safetensors,config.json}              Stage I  PhyVAE-Large, c16p16 (249M)
    <repo>/pflowft/{model.safetensors,config.json}             Stage II PFlowFT-Small (138M), release model
    <repo>/pflowft_submission/{model.safetensors,config.json}  Stage II PFlowFT-Small, original submission

Example
-------
>>> from lgs_hub import load_lgs, rollout
>>> vae, model, cfg = load_lgs("pflowft", device="cuda")
>>> fields = rollout(vae, model, frames, steps=10, nfe=cfg["recommended_inference"]["nfe"])

``frames`` is a sequence of four tensors, oldest first, each ``(B, 3, 128, 128)`` in
the normalized c3p128 layout produced by ``pygpt_dataset`` / ``preprocess/``
(systems with fewer than three physical channels are zero-padded).
"""

import json
from pathlib import Path

import torch

HF_REPO_ID = "Zituo/latent-generative-solver"
VARIANTS = ("phyvae", "pflowft", "pflowft_submission")


def _fetch(variant, repo_id=HF_REPO_ID, revision=None, local_dir=None):
    """Return (state_dict, config) for one released variant."""
    from safetensors.torch import load_file

    if variant not in VARIANTS:
        raise ValueError("variant must be one of {}".format(VARIANTS))
    if local_dir is not None:
        root = Path(local_dir) / variant
        weights, config = root / "model.safetensors", root / "config.json"
    else:
        from huggingface_hub import hf_hub_download

        weights = hf_hub_download(repo_id, variant + "/model.safetensors", revision=revision)
        config = hf_hub_download(repo_id, variant + "/config.json", revision=revision)
    return load_file(str(weights)), json.loads(Path(config).read_text())


def _build(config):
    import pygpt_network

    cls = getattr(pygpt_network, config["class"])
    return cls(**config["kwargs"])


def load_phyvae(device="cuda", repo_id=HF_REPO_ID, revision=None, local_dir=None):
    state_dict, config = _fetch("phyvae", repo_id, revision, local_dir)
    vae = _build(config)
    vae.load_state_dict(state_dict, strict=True)
    return vae.eval().to(device)


def load_pflowft(variant="pflowft", device="cuda", repo_id=HF_REPO_ID, revision=None, local_dir=None):
    if variant == "phyvae":
        raise ValueError("use load_phyvae for the PhyVAE")
    state_dict, config = _fetch(variant, repo_id, revision, local_dir)
    model = _build(config)
    model.load_state_dict(state_dict, strict=True)
    return model.eval().to(device), config


def load_lgs(variant="pflowft", device="cuda", repo_id=HF_REPO_ID, revision=None, local_dir=None):
    """Load the frozen PhyVAE together with a PFlowFT variant."""
    vae = load_phyvae(device, repo_id, revision, local_dir)
    model, config = load_pflowft(variant, device, repo_id, revision, local_dir)
    return vae, model, config


@torch.no_grad()
def encode_frames(vae, frames):
    """Encode four pixel frames (oldest first) to their posterior-mean latents."""
    if len(frames) != 4:
        raise ValueError("LGS conditions on exactly four frames")
    use_cuda = frames[0].is_cuda
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
        return tuple(vae.encode(frame.float())[0].detach() for frame in frames)


@torch.no_grad()
def rollout(vae, model, frames, steps, nfe=1, transition="release-manifold", return_latents=False):
    """Autoregressively predict ``steps`` future frames.

    ``transition="release-manifold"`` decodes and re-encodes each prediction
    before it re-enters the four-frame history (the protocol used for every
    reported number); ``"latent"`` keeps the raw latent prediction.
    Returns a tensor ``(B, steps, 3, 128, 128)`` of decoded fields.
    """
    from eval_rebuttal.rollout import LatentFlowStepper, ReleaseManifoldLatentFlowStepper

    if transition == "release-manifold":
        stepper = ReleaseManifoldLatentFlowStepper(model, vae, nfe=nfe)
    elif transition == "latent":
        stepper = LatentFlowStepper(model, nfe=nfe)
    else:
        raise ValueError("transition must be 'release-manifold' or 'latent'")

    state = encode_frames(vae, frames)
    use_cuda = frames[0].is_cuda
    fields, latents = [], []
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
        for _ in range(steps):
            state, latent = stepper.step(state)
            latents.append(latent)
            fields.append(vae.decode(latent).float())
    fields = torch.stack(fields, dim=1)
    if return_latents:
        return fields, torch.stack(latents, dim=1)
    return fields

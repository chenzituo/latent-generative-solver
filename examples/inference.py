"""Roll out a released LGS checkpoint from four context frames.

Run from the repository root:

    # plumbing check with random context frames
    python examples/inference.py --demo --steps 5

    # real data: a tensor of shape (B, 4, 3, 128, 128), oldest frame first, in the
    # normalized c3p128 layout produced by pygpt_dataset / preprocess/
    python examples/inference.py --input context.pt --steps 10 --output rollout.pt
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lgs_hub import HF_REPO_ID, load_lgs, rollout  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", default="pflowft", choices=["pflowft", "pflowft_submission"])
    parser.add_argument("--repo-id", default=HF_REPO_ID)
    parser.add_argument("--local-dir", default=None, help="load from a local snapshot instead of the Hub")
    parser.add_argument("--input", default=None, help="torch file holding a (B, 4, 3, 128, 128) tensor")
    parser.add_argument("--demo", action="store_true", help="use random context frames")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--nfe", type=int, default=None, help="Euler steps per transition (default: variant's recommended value)")
    parser.add_argument("--output", default="rollout.pt")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if not torch.cuda.is_available() and args.device.startswith("cuda"):
        sys.exit("A CUDA GPU is required: the attention layers use flash-attn.")

    vae, model, config = load_lgs(args.variant, args.device, repo_id=args.repo_id, local_dir=args.local_dir)
    nfe = args.nfe or config["recommended_inference"]["nfe"]

    if args.demo:
        context = torch.randn(2, 4, 3, 128, 128)
    elif args.input:
        context = torch.load(args.input, map_location="cpu")
    else:
        sys.exit("pass --input or --demo")
    if context.ndim != 5 or tuple(context.shape[1:]) != (4, 3, 128, 128):
        sys.exit("context must have shape (B, 4, 3, 128, 128); got {}".format(tuple(context.shape)))

    frames = tuple(context[:, i].to(args.device) for i in range(4))
    fields = rollout(vae, model, frames, steps=args.steps, nfe=nfe)
    torch.save(fields.cpu(), args.output)
    print("variant={} nfe={} -> {} {}".format(args.variant, nfe, args.output, tuple(fields.shape)))


if __name__ == "__main__":
    main()

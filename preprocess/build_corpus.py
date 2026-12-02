"""
build_corpus.py — orchestrator that assembles the unified c3p128 corpus.

Pulls per-system readers from the four collection modules in this directory
(`fno`, `pdearena`, `pdebench`, `thewell`), maps each to the c3p128 layout
defined in `channel_map.yaml`, and produces:

  - a `ConcatDataset` over the 16 paper systems
  - a per-sample weight vector for `DistributedWeightedSampler`
  - byte-count and per-system size report (cite paper App. dataset section)

The same logic is used in production training via `dataset.CompileDataset` and
`latent_db.pygpt_dataset.CompileDataset`; this script is the standalone entry
point reviewers run after downloading the source datasets per
`preprocess/DOWNLOAD.md`.

Usage:
    python preprocess/build_corpus.py --data_root <DATA_ROOT> --subcat train
"""
import argparse
import sys
import time
import torch
from torch.utils.data import ConcatDataset, Subset

# Per-system readers (merged from legacy/pygpt_utils_*.py)
from fno import (
    read_fnov, static_fnov, video_fnov, raw_fnov,
)
from pdearena import (
    read_pdearena_smoke, read_pdearena_smoke_uncond,
    static_pdearena_smoke, static_pdearena_smoke_uncond,
    video_pdearena_smoke, video_pdearena_smoke_uncond,
    raw_pdearena_smoke, raw_pdearena_smoke_uncond,
    read_pdearena_swe, static_pdearena_swe, video_pdearena_swe, raw_pdearena_swe,
)
from pdebench import (
    read_pdebench_cns, static_pdebench_cns, video_pdebench_cns, raw_pdebench_cns,
    read_pdebench_swe, static_pdebench_swe, video_pdebench_swe, raw_pdebench_swe,
    read_pdebench_dr,  static_pdebench_dr,  video_pdebench_dr,  raw_pdebench_dr,
)
from thewell import (
    read_well_grayscott,     static_well_grayscott,     video_well_grayscott,     raw_well_grayscott,
    read_well_activematter,  static_well_activematter,  video_well_activematter,  raw_well_activematter,
    read_well_planetswe,     static_well_planetswe,     video_well_planetswe,     raw_well_planetswe,
    read_well_rayleighbenard,static_well_rayleighbenard,video_well_rayleighbenard,raw_well_rayleighbenard,
    read_well_shearflow,     static_well_shearflow,     video_well_shearflow,     raw_well_shearflow,
    read_well_turrad,        static_well_turrad,        video_well_turrad,        raw_well_turrad,
    read_well_viscoelastic,  static_well_viscoelastic,  video_well_viscoelastic,  raw_well_viscoelastic,
)


# Per-system entries: (label, read_fn, args, dataset_factory). `dataset_factory`
# is one of static_X / video_X / raw_X depending on the training mode.
SYSTEMS = [
    ("FNO-v3",  read_fnov,                    dict(mode='3'), video_fnov),
    ("FNO-v4",  read_fnov,                    dict(mode='4'), video_fnov),
    ("FNO-v5",  read_fnov,                    dict(mode='5'), video_fnov),
    ("PA-NS",   read_pdearena_smoke,          dict(),         video_pdearena_smoke),
    ("PA-NSC",  read_pdearena_smoke_uncond,   dict(),         video_pdearena_smoke_uncond),
    ("PA-SWE",  read_pdearena_swe,            dict(),         video_pdearena_swe),
    ("PB-CNSL", read_pdebench_cns,            dict(),         video_pdebench_cns),
    ("PB-SWE",  read_pdebench_swe,            dict(),         video_pdebench_swe),
    ("PB-DR",   read_pdebench_dr,             dict(),         video_pdebench_dr),
    ("W-GS",    read_well_grayscott,          dict(),         video_well_grayscott),
    ("W-AM",    read_well_activematter,       dict(),         video_well_activematter),
    ("W-SWE",   read_well_planetswe,          dict(),         video_well_planetswe),
    ("W-RB",    read_well_rayleighbenard,     dict(),         video_well_rayleighbenard),
    ("W-SF",    read_well_shearflow,          dict(),         video_well_shearflow),
    ("W-TR",    read_well_turrad,             dict(),         video_well_turrad),
    ("W-VE",    read_well_viscoelastic,       dict(),         video_well_viscoelastic),
]


def build(ratio: float = 1.0, subcat: str = "train"):
    """Read all 16 systems, return (ConcatDataset, sample_weights, per_system_sizes)."""
    datasets = []
    sizes = {}
    weights = []
    for label, read_fn, kw, factory in SYSTEMS:
        t0 = time.time()
        result = read_fn(ratio=ratio, subcat=subcat, **kw)
        # Some readers return (storage, indicator); some return storage only.
        if isinstance(result, tuple):
            storage, indicator = result
            ds = factory(storage, indicator)
        else:
            storage = result
            ds = factory(storage)
        n = len(ds)
        datasets.append(ds)
        sizes[label] = (n, tuple(storage.shape))
        # Inverse-frequency weighting per system (matches DistributedWeightedSampler use)
        w = [1.0 / max(n, 1)] * n
        weights.extend(w)
        elapsed = time.time() - t0
        print(f"  [{label:>7s}] {n:>7d} samples  shape={tuple(storage.shape)}  ({elapsed:.1f}s)", flush=True)

    combined = ConcatDataset(datasets)
    weights_t = torch.tensor(weights, dtype=torch.double)
    return combined, weights_t, sizes


def report_bytes(sizes: dict):
    total_bytes = 0
    for label, (n, shape) in sizes.items():
        # float16 on disk = 2 bytes/element. Shape includes batch dim.
        nbytes = 2
        for d in shape:
            nbytes *= int(d)
        total_bytes += nbytes
        print(f"  {label:>7s}  {n:>7d} samples  ~{nbytes/1e9:6.2f} GB (float16)")
    print(f"  {'TOTAL':>7s}  {'':>7s}          ~{total_bytes/1e9:6.2f} GB (float16)")
    print("  (cite paper App. dataset section: expected ~233 GB; per-system within 1%)")


def main():
    ap = argparse.ArgumentParser(description="Build the LGS unified c3p128 corpus.")
    ap.add_argument("--data_root",
                    help="Path to root containing raw datasets. If set, exported to "
                         "the readers via the file_path module-level variable.")
    ap.add_argument("--ratio",   type=float, default=1.0, help="Subsampling ratio per system")
    ap.add_argument("--subcat",  choices=["train", "val", "test"], default="train")
    ap.add_argument("--report-only", action="store_true",
                    help="Print per-system sizes / byte counts and exit (no DataLoader)")
    args = ap.parse_args()

    if args.data_root:
        # Reader modules consult `file_path` at the top of each module.
        for mod_name in ("fno", "pdearena", "pdebench", "thewell"):
            mod = sys.modules[mod_name]
            mod.file_path = args.data_root.rstrip("/") + "/"

    print(f"Building corpus: subcat={args.subcat}  ratio={args.ratio}")
    combined, weights, sizes = build(ratio=args.ratio, subcat=args.subcat)
    print(f"\nTotal samples in corpus: {len(combined)}")
    report_bytes(sizes)


if __name__ == "__main__":
    main()

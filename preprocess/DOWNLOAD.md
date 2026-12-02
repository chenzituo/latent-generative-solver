# Source datasets

LGS is trained on 16 systems drawn from four public collections. The data are
not redistributed here: download each collection from its official source
(license terms are set by each provider; see the linked pages), place it under
one root directory `<DATA_ROOT>`, and build the unified c3p128 corpus with
`build_corpus.py`.

| Collection | Systems | Official source | Reader |
|---|---|---|---|
| FNO Navier–Stokes (Li et al., ICLR 2021) | FNO-v3, FNO-v4, FNO-v5 | <https://github.com/neuraloperator/neuraloperator> (data links in the original FNO release) | `fno.py::read_fnov(mode='3'\|'4'\|'5')` |
| PDEArena (Gupta & Brandstetter, 2022) | PA-NS, PA-NSC, PA-SWE | <https://github.com/pdearena/pdearena>, data at <https://huggingface.co/pdearena> | `pdearena.py` |
| PDEBench (Takamoto et al., NeurIPS 2022 D&B) | PB-CNSL, PB-CNSH, PB-SWE | <https://github.com/pdebench/PDEBench>, data at DaRUS <https://doi.org/10.18419/darus-2986> | `pdebench.py` |
| The Well (Ohana et al., NeurIPS 2024 D&B) | W-GS, W-AM, W-SWE, W-RB, W-SF, W-TR, W-VE | <https://github.com/PolymathicAI/the_well> | `thewell.py` (one `read_well_*` per system) |

Channel mapping into the three-channel 128×128 layout is documented in
`channel_map.yaml`. Systems with fewer than three physical channels are padded;
FNO-v (single scalar) fills the remaining channels via `pygpt_utils.rand_gen()`.

The Kolmogorov-flow adaptation experiment (`kolmogorov.py`) reads a
pre-generated tensor `kolmogorov/nu_0p0045_2500_8f_uv_128.pt`
(2500 trajectories × 8 frames × 2 velocity channels); see the paper appendix
for the generation setup.

## Build the corpus

```bash
export PYTHONPATH=$PWD
python preprocess/build_corpus.py --data_root <DATA_ROOT> --subcat train
```

This assembles a `ConcatDataset` over the 16 systems with per-sample weights for
`DistributedWeightedSampler` and prints a per-system size report. Production
training reads the same readers through `pygpt_dataset.CompileDataset` and the
pre-encoded latent database in `latent_db/`.

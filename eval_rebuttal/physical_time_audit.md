# Stored-frame cadence and rollout duration audit

Audited 2026-07-24 against the public dataset documentation/generation
configuration, the original public time coordinates where available, the
processed files under `<DATA_ROOT>`, and the active readers in
`pygpt_utils_raw.py`.

## Interpretation

One reported LGS rollout step is one transition between adjacent frames in the
processed evaluation trajectory. This is the **stored-frame cadence**, not
necessarily the numerical solver's internal integration step. “Simulation-time
units” below means that the provider does not assign an SI unit to the
coordinate.

| System | Evaluated stored-frame cadence | 5-step duration | 10-step duration | 20-step duration |
|---|---:|---:|---:|---:|
| FNO-v3 | 1 sim. unit | 5 | 10 | 20 |
| FNO-v4 | 0.6 sim. unit | 3 | 6 | 12 |
| FNO-v5 | 1 sim. unit | 5 | 10 | — |
| PA-NS | 1.5 sim. units | 7.5 | 15 | 30 |
| PA-NSC | 6 sim. units | 30 | 60 | — |
| PA-SWE | irregular, 5 or 6 h | 27–28 h | 54–55 h | 109–110 h |
| PB-CNSH | 0.05 sim. unit | 0.25 | 0.5 | — |
| PB-CNSL | 0.05 sim. unit | 0.25 | 0.5 | — |
| PB-SWE | 0.01 s | 0.05 s | 0.10 s | 0.20 s |
| W-AM | 0.25 s | 1.25 s | 2.5 s | 5 s |
| W-GS | 100 s | 500 s | 1,000 s | 2,000 s |
| W-RB | 0.25 sim. unit | 1.25 | 2.5 | 5 |
| W-SF | 0.1 sim. unit | 0.5 | 1 | 2 |
| W-SWE | 1 h | 5 h | 10 h | 20 h |
| W-TR | 1.597033 sim. units | 7.985165 | 15.97033 | 31.94066 |
| W-VE | 1 or 4 sim. units | 5 or 20 | 10 or 40 | — |

The em dash means that the trajectory does not contain 20 future frames after
the four-frame context. The raw 20-transition W-VE spans would be 20 or 80
simulation-time units, but that horizon is not part of the reported evaluation.
The 5/10-step results contain 16 systems; the 20-step results contain the 11
systems without an em dash.

## Provenance and preprocessing checks

### Fourier Neural Operator Navier–Stokes

The public FNO configurations pair `(nu, T)` values `(1e-3, 50)`,
`(1e-4, 30)`, and `(1e-5, 20)` with 50, 50, and 20 stored frames,
respectively. The local files have those same temporal lengths; spatial
upsampling does not change the time axis. The generation code uses a much
smaller internal solver step and records snapshots uniformly, so that
integration step must not be reported as the rollout interval.

Sources: [FNO paper](https://arxiv.org/abs/2010.08895) and
[FNO data repository](https://github.com/li-Pingan/fourier-neural-operator).

### PDEArena

The active evaluation mapping is by reader/toggle: `PA-NS` is toggle 3 and
uses the 56-frame conditioned Navier–Stokes data (`dt=1.5`), while `PA-NSC`
is toggle 4 and uses the 14-frame unconditioned data (`dt=6` after temporal
sampling by four). This binding is recorded explicitly because the short
labels can otherwise suggest the opposite mapping.

The public shallow-water NetCDF coordinate is measured in hours. Its 88
timestamps have adjacent integer gaps of 5 or 6 hours, producing exact
minimum/maximum spans of 27–28, 54–55, and 109–110 hours at the three
horizons. The local reader keeps all 88 frames without further temporal
subsampling.

Sources:
[PDEArena generation documentation](https://pdearena.github.io/pdearena/data/),
[Navier–Stokes configuration](https://github.com/pdearena/pdearena/blob/main/pdedatagen/configs/navierstokes2dsmoke.yaml),
[Navier–Stokes writer](https://github.com/pdearena/pdearena/blob/main/pdedatagen/navier_stokes.py),
and
[ShallowWater-2D archive](https://huggingface.co/datasets/pdearena/ShallowWater-2D).

### PDEBench

Both compressible Navier–Stokes regimes use `dt_save=0.05` and contain 21
frames from time 0 to 1. The radial dam-break shallow-water configuration
uses 100 intervals over 1 second and stores 101 frames. The processed files
retain these temporal axes.

Sources:
[PDEBench repository](https://github.com/pdebench/PDEBench),
[random compressible-flow configuration](https://github.com/pdebench/PDEBench/blob/main/pdebench/data_gen/data_gen_NLE/CompressibleFluid/config/args/2D_Multi_Rand.yaml),
[turbulent compressible-flow configuration](https://github.com/pdebench/PDEBench/blob/main/pdebench/data_gen/data_gen_NLE/CompressibleFluid/config/args/2D_Multi_Turb.yaml),
[radial dam-break configuration](https://github.com/pdebench/PDEBench/blob/main/pdebench/data_gen/configs/radial_dam_break.yaml),
and [provider archive](https://darus.uni-stuttgart.de/dataset.xhtml?persistentId=doi:10.18419/darus-2986).

### The Well

The provider pages distinguish stored-frame cadence from the solver step.
The local readers preserve cadence for active matter, planetswe,
Rayleigh–Bénard, shear flow, and turbulent radiative layers.

Two local conversions need explicit treatment:

- Gray–Scott public snapshots are 10 seconds apart, but exact comparison of
  public and local arrays shows `local[j] == public[10*j + 1]` (including the
  last pair `local[99] == public[991]`). The evaluated cadence is therefore
  100 seconds.
- Viscoelastic CAR/EIT 60-frame trajectories are divided into three adjacent
  20-frame segments. Local trajectory metadata preserve cadence 1 for
  AH/CAR/EIT and cadence 4 for transition trajectories, so durations are
  trajectory-dependent rather than a single dataset-wide value.

Sources: The Well
[data format](https://polymathic-ai.org/the_well/data_format/) and dataset
pages for
[active matter](https://polymathic-ai.org/the_well/datasets/active_matter/),
[Gray–Scott](https://polymathic-ai.org/the_well/datasets/gray_scott_reaction_diffusion/),
[planetswe](https://polymathic-ai.org/the_well/datasets/planetswe/),
[Rayleigh–Bénard](https://polymathic-ai.org/the_well/datasets/rayleigh_benard/),
[shear flow](https://polymathic-ai.org/the_well/datasets/shear_flow/),
[turbulent radiative layer](https://polymathic-ai.org/the_well/datasets/turbulent_radiative_layer_2D/),
and
[viscoelastic instability](https://polymathic-ai.org/the_well/datasets/viscoelastic_instability/).

## Machine-readable record

`physical_time.json` contains the same provenance. Scalar-cadence systems use
`dt`; irregular or trajectory-dependent systems provide exact horizon values
under `durations`. `physical_time.py` validates both forms and refuses to
infer missing values from array length alone.

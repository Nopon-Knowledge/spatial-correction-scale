<h1 align="center">How Local Is Local Enough?</h1>
<p align="center"><strong>Measuring the Spatial Scale of Photometric Correction in Adverse Weather Restoration</strong></p>
<p align="center">Original PyTorch implementation · December 2026 submission</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#data">Data</a> ·
  <a href="#training-and-inference">Training and inference</a> ·
  <a href="#paper-experiments">Paper experiments</a> ·
  <a href="#reference-results">Reference results</a>
</p>

A restoration model can adjust color and brightness across an entire image, or vary its correction from one small region to the next. How fine does that grid need to be for rain, haze, and snow?

![Two plots compare model-fit error and clean-reference PSNR as the grid gets finer. Haze gains the most in PSNR. Five bars below count the views where a closer fit increases clean-image error.](docs/figures/scale-curves.png)

**Reading the figure.** Each weather group contains 192 test views. From 16 to 32 cells per axis, the finer grid matched the model more closely but increased RGB error against the clean image in **272 of 576 views (47.2%)**. Panel b shows luminance PSNR gains over the shared tone curve F. The separate snow endpoint uses the paired full-output scores from the per-view records.

## Quick start

The CPU example generates its own rain, haze, and snow pairs. It trains a small network, restores a test image, and writes measurements to disk. Use Python 3.10 or later and choose a new or empty output directory.

```bash
git clone https://github.com/Nopon-Knowledge/spatial-correction-scale.git
cd spatial-correction-scale
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python scripts/smoke.py work/smoke
```

On Windows, create the environment with `py -3.11 -m venv .venv` and activate it in PowerShell with `.\.venv\Scripts\Activate.ps1`. Then run the same installation and smoke-test commands.

| Open under `work/smoke/` | What it shows |
| --- | --- |
| `restored.png` | The image produced by the action the selector chose |
| `diagnostics/per_view.csv` | Per-view scores at each scale, including model-fit and clean-reference errors |
| `summary/quality_by_weather.csv` | Quality by weather and the equally weighted average across weather groups |

<details>
<summary><strong>Run only the scale diagnostic and regression tests</strong></summary>

The fixture includes analytical endpoints, so this path needs no trained weights.

```bash
python -m spatial_scale example work/fixture
python -m spatial_scale evaluate work/fixture/manifest.csv work/offline
python -m unittest discover -s tests -v
```

</details>

## How the measurement works

1. **Generate the endpoints.** In one forward pass on a degraded input X, the B2 model produces a preliminary restoration Y₀ and a fully corrected output C.
2. **Sweep the spatial scale.** For each image, fit a shared tone curve F from Y₀ to C. Hold F fixed and fit local gain and bias fields on grids with 2, 4, 8, 16, or 32 cells per axis. Compare each candidate with both C (model fidelity) and the registered clean image Y (restoration quality).
3. **Choose a scale at inference.** The selector reads X and Y₀, then chooses to skip correction, apply a global head, or apply one of three local heads. At most one correction head runs per image. The clean reference is only needed to score the result.

## Data

Supply a UTF-8 CSV with one degraded/clean pair per row. Paths are relative to the manifest. Two views of the same scene share a scene ID and split.

```csv
id,split,scene,weather,x,y
TR-001-A,test,TR-001,rain,degraded/TR-001-A.png,clean/TR-001-A.png
TR-001-B,test,TR-001,rain,degraded/TR-001-B.png,clean/TR-001-B.png
```

| Input | Format and use |
| --- | --- |
| `x`, `y` | Registered 8-bit RGB images or floating-point sRGB arrays in `[0, 1]`, stored as H × W × 3 `.npy` files |
| `y0`, `c` | Optional unclipped, unquantized floating-point endpoints from the same forward pass. Alternatively, pass a B2 checkpoint to `evaluate`. |
| `depth` | Optional H × W floating-point depth array for controlled haze. Larger values mean greater distance. Use one held-out clean image per scene, with the same path for `x` and `y`. |

Training and validation each require `rain`, `haze`, and `snow`. Use `test` for the primary evaluation. External evaluations can use additional weather labels. The paper uses 9,600 training pairs, 960 validation pairs, and 576 test pairs at 512 × 512. The loader checks unique view IDs, scene membership, cross-split path reuse, and paired image dimensions. Check geometric alignment, sequence independence, and duplicate content under different filenames when preparing your data.

## Training and inference

With a manifest at `data/core.csv`, train B0 and B2, the four heads, and the routing models. Use a separate directory for each seed. The loop below uses Bash.

```bash
for stage in B0 B2 G D4 D16 D32 selector gate; do
  python -m spatial_scale.training "$stage" data/core.csv runs/s101 --seed 101
done
```

```bash
# Restore one image. PNG is for display, floating-point NPY for measurement.
python -m spatial_scale restore input.png restored.png runs/s101 --action routed
python -m spatial_scale restore input.png raw.npy runs/s101 --action B2

# Measure the fitted scales, evaluate routing, and summarize the scale sweep.
python -m spatial_scale evaluate data/core.csv runs/s101/scale --checkpoint runs/s101/B2.pt
python -m spatial_scale.studies policies data/core.csv runs/s101/routing --run runs/s101
python -m spatial_scale.report runs/s101/summary runs/s101/scale/per_view.csv
```

<details>
<summary><strong>Training defaults, actions, and optional metrics</strong></summary>

- B0 and B2 train independently. Each uses 8,000 encoder pretraining steps and 60,000 joint training steps. A batch contains 12 paired 256 × 256 crops, split equally across the three weather groups. Two independent crops of the same degraded view form a positive pair.
- B2 predicts bounded log-gain and bias on a stride-16 grid. It upsamples both fields bilinearly before exponentiating the log-gain. Each deployment head trains for 60,000 steps with the backbone and its normalization state frozen.
- Per-candidate training PSNR supplies the selector targets. Validation determines the checkpoint and skip threshold. Each stage records its configuration, seed, and manifest SHA-256 in the run directory.
- Single-image actions include `B0`, `B2`, `skip`, `G`, `D4`, `D16`, `D32`, `routed`, and `gate`. For LPIPS, install `python -m pip install -e '.[perceptual]'` and add `--lpips` to evaluation. AlexNet v0.1 requires pretrained weights on first use.

</details>

## Paper experiments

| Study | Question | Entry point |
| --- | --- | --- |
| E0–E2 · Scale sweep | How closely does each scale match the model and the clean image? | `evaluate` compares skip, shared affine, F, S2–S32, and C. A B2 checkpoint also enables the spatially averaged coefficient control. |
| E3 · Color capacity | Can a richer global color transform explain the gains? | `studies capacity` fits affine maps, color matrices, curves, LUTs, and grids on four interleaved pixel folds. |
| E4–E5 · Controlled haze | Do haze extent and correction placement matter when the transmission histogram or correction energy is fixed? | `studies haze` varies correlation length and tests shifted, block-permuted, and reprojected corrections. Add `--depth` for depth-dependent haze. |
| E6 · Independent heads | Does the scale ordering persist after training each head independently? | Train `G`, `D4`, `D16`, and `D32`, then run `studies policies`. The three local heads have equal parameter counts. |
| E7 · Transfer | Does the measurement transfer to other teachers and degradations? | Train a Restormer-style, PromptIR-style, or local-LUT teacher. Run `evaluate` with each teacher's own endpoints. |
| E8–E9 · Routing and cost | How close is the selector to the best available action, and what does it cost? | `studies policies` reports action scores, shortfalls, and scene intervals. `studies profile` measures runtime by size and precision. |
| E10 · Individual views | Which images represent typical, extreme, and near-zero changes? | `evaluate` selects P10, P50, P90, and near-zero cases by weather. `studies patch` exports luminance and error differences for a shared window. |

<details>
<summary><strong>Commands for individual experiments</strong></summary>

```bash
python -m spatial_scale.studies capacity data/core.csv runs/s101/capacity --run runs/s101
python -m spatial_scale.studies haze data/fog.csv runs/s101/haze --run runs/s101
python -m spatial_scale.studies patch data/core.csv runs/s101/window --run runs/s101 --id TH-077-B --left 192 --top 128
python -m spatial_scale.studies profile data/core.csv runs/s101/timing --run runs/s101 --device cuda --size 512 --precision fp32
python -m spatial_scale.training LocalLUT data/core.csv runs/s101
python -m spatial_scale evaluate data/core.csv runs/s101/lut-scale --checkpoint runs/s101/LocalLUT.pt
```

For E3, use `--probes 32` to estimate effective degrees of freedom. For five-seed comparisons, pass one per-view file for each seed (101, 307, 509, 701, 907) to `spatial_scale.report`. The default contrast is S16 minus S4. For deployment scores, use `--contrast selected D16`.

</details>

## Reference results

To audit the 576 rounded per-view records distributed with the submission, run the following command from the repository root.

```bash
python -X utf8 reference/check_endpoints.py
```

| Mean luminance PSNR across weather groups | dB |
| --- | ---: |
| Fixed 16 × 16 head (D16) | 27.95696 |
| Selected action | 27.98850 |

The per-view scores give a selector gain of **0.03154 dB** over D16. The archived E8 summary table reports 0.037 dB for the same contrast. The audit also identifies seven snow views where an observed candidate scored higher than the recorded best-action label. New runs of `studies policies` compute the upper bound from all five measured candidates. View IDs connect those outputs to the archived records. [Experimental tables and per-view records](reference/e0_e10.md)

<details>
<summary><strong>Numerical conventions, model sizes, and validation scope</strong></summary>

- **Fitting.** F uses a 17-knot monotone piecewise-linear curve per channel, uniformly spaced over [0, 1], with linear extrapolation. Each local grid has k + 1 knots per axis for k cells. The fit uses pixel-area-weighted zero-mean coefficient fields and unregularized constrained least squares in float64, starting from zero. The post-hoc stopping rule returns the coarsest candidate within 0.02 dB of the best per-view luminance PSNR.
- **Metrics.** Fit-MSE compares unclipped RGB with C. Clean-MSE compares it with Y. CSV files store raw means. Multiply by 1,000 to obtain the units in the paper tables. Y-PSNR and valid-window Y-SSIM use clipped sRGB and limited-range luminance. Color error is CIELAB ΔE76 under D65.
- **Intervals.** Scene intervals use 10,000 bootstrap draws stratified by weather and keep both views of each sampled scene together. Across seeds, the report uses a two-sided paired t interval on the macro-average differences.
- **Configuration.** The default B2 has 7,790,901 parameters, including 3,302 in DSPC. G has 31,987 and each local head has 32,185. The paper reports 18.42 M for the frozen backbone, 32,144 for G, and 32,272 per local head. The backbone follows [AirNet](https://github.com/XLearning-SCU/2022-CVPR-AirNet).
- **Availability and checks.** The release contains rounded per-view scores and a synthetic fixture. Original training images, floating-point predictions, and trained checkpoints are separate inputs. The December 2026 CPU checks on Apple Silicon covered ten regression tests, a full-size B2 forward pass, reduced training and routing, checkpoint reloads, three alternative teachers, and a 512 × 512 synthetic scale sweep. CUDA/FP16, optional LPIPS, and full-budget runs on the original cohort require separate validation.

</details>

Released under the [MIT License](LICENSE).

# MPADMM-Net: closed-form unrolling of a four-phase ADMM solver for brain tissue segmentation

Companion code for the paper
**"MPADMM-Net: closed-form unrolling of a four-phase ADMM solver for brain
tissue segmentation"** (Shuaijie Li, Henan University of Science and Technology).

Release `v1.0` reproduces every number and figure in the manuscript.  The
commands are listed under [Reproducing the paper](#reproducing-the-paper);
the pre-computed results that the tables are built from are in `results/`, so
a reviewer can check the paper without training anything.

It contains:

1. **A clean PyTorch implementation** of MPADMM-Net, a deep-unrolled
   segmentation network in which *every stage corresponds exactly to one
   iteration of ADMM applied to the convex-relaxed multi-phase Potts model*.
2. **No black-box CNN backbone** — the only learnable parameters are the
   per-stage algorithmic quantities μᵏ, βᵏ, ρᵏ, ηᵏ, αᵏ (fidelity, TV weight,
   two dual step-sizes, and mean-update gate); a single 1×1 refine head is
   initialised to the identity and acts as an optional channel mixer.
3. **A closed-form (non-iterative) Poisson sub-problem solve** via the 2-D
   orthonormal DCT, exact to machine precision and fully differentiable.
4. **A complete IBSR experimental pipeline**: intensity-based label inference,
   leave-one-subject-out training/evaluation, and the full metric suite
   (Dice / IoU / sensitivity / specificity / HD95 / ASSD + paired tests).
5. **Two baselines** for the same protocol: a classical (untrained) ADMM
   solver and two learned baselines (U-Net, PottsMGNet-style).
6. **Synthetic-data scripts** that run with no external dataset at all.

## Reproducing the paper

### 0. Data

The paper uses the IBSR NIfTI release, 18 subject folders `IBSR_01/ ... IBSR_18/`
placed at `./data/IBSR_nifti_stripped/`.  The volumes are distributed by NITRC
under its own terms and are **not** included in this repository.  Any other
location works: pass `--root <path>`, or export `IBSR_ROOT=<path>`.

No dataset at hand?  A synthetic four-phase phantom reproduces the whole
pipeline end to end:

```bash
python _dev/build_fake_ibsr.py --out ./fake_ibsr
python run_ibsr_experiments.py --root ./fake_ibsr --out ./outputs/smoke \
    --max-subjects 2 --epochs 1 --methods admm mpadmm unet
```

### 1-3. The three runs (same 18-fold, 30-epoch protocol)

```bash
# (1) classical ADMM K=2,4,8 + MPADMM-Net + PottsMGNet    ~38 h on one TITAN X
python run_ibsr_experiments.py --root ./data/IBSR_nifti_stripped \
    --out ./outputs/ibsr_results --methods admm mpadmm pottsmgnet \
    --admm-K 2 4 8 --max-subjects 18 --epochs 30 --device auto --mem-guard auto

# (2) protocol-matched U-Net: mask input channel + full-field-of-view loss   ~2.8 h
python run_ibsr_experiments.py --root ./data/IBSR_nifti_stripped \
    --out ./outputs/fair_unet_solo --methods unet --unet-mask-input --full-fov-loss \
    --max-subjects 18 --epochs 30 --device auto \
    --dump-preds ./outputs/preds_unet_fair --resume

# (3) scalar-only ablation, 60 parameters                                ~24 h
python run_ibsr_experiments.py --root ./data/IBSR_nifti_stripped \
    --out ./outputs/scalar_matched --methods mpadmm --mpadmm-variant scalar \
    --n-stages 8 --max-subjects 18 --epochs 30 --device auto --resume
```

Run (2) without `--unet-mask-input --full-fov-loss` and you get the older,
foreground-only-supervised U-Net, which is **not** the one in Table 1.

Every run accepts `--resume`: folds whose partial file `_partial_<tag>.json`
already exists are skipped, so an interrupted session continues where it stopped.
`run_pipeline.ps1` chains (2) and (3) and the merge below under a single-instance
lock, which is the practical way to run this overnight.

### 4. Merge into the paper's tables

```bash
python _dev/merge_revision.py --base outputs/ibsr_results/results_per_case.csv \
    --replace U-Net=outputs/fair_unet_solo/results_per_case.csv \
    --replace MPADMM-Scalar=outputs/scalar_matched/results_per_case.csv \
    --out-dir outputs/revision_v1
```

This writes `merged_results_per_case.csv`, `merged_tables.md` (Tables 1-4) and
`merged_stats.json`, recomputing every mean, standard deviation, paired test and
the Benjamini-Hochberg adjustment.

### 5. Figures

```bash
python _dev/make_bars.py \
    --results outputs/revision_v1/merged_results_per_case.csv \
    --scalar  outputs/scalar_matched/results_per_case.csv \
    --outdir  paper_figs            # Figures 4, 5 and 7
```

The qualitative panels (Figures 2, 3 and 8) are assembled from the per-slice
predictions written by `--dump-preds`; no retraining is needed to change slices,
columns or colours.

### 6. Audit the statistics without retraining

```bash
python _dev/verify_stats.py      # recompute Table 3, the Wilcoxon check and BH
python _dev/verify_stats.py --out results/paired_tests_recomputed.md
```

This reads `results/merged_results_per_case.csv`, recomputes the 27 paired
t-tests, the Wilcoxon signed-rank check and the Benjamini-Hochberg q-values,
prints them next to the values quoted in the paper, and exits with a non-zero
status if any cell disagrees. It needs no GPU and runs in about a second, so it
doubles as a regression test after any re-run.

## What is in `results/`

| File | Contents |
|---|---|
| `merged_results_per_case.csv` | 18 subjects × 6 methods + the scalar-only rows, all six metric families — the source of Tables 1-4 |
| `results_per_case_admm_mpadmm_potts.csv` | the original run (ADMM K=2/4/8, MPADMM-Net, PottsMGNet) |
| `results_per_case_unet_fair.csv` | the protocol-matched U-Net |
| `results_per_case_scalar_only.csv` | the scalar-only ablation |
| `merged_tables.md`, `merged_stats.json` | the rendered tables and every paired test / BH value |
| `stats_original_run.txt` | parameter counts, per-slice timings, training seconds of the first run |

Hyper-parameters of this release: Adam with learning rate 3x10^-3 (the script
default), batch size 4 (memory-probe adaptive), 30 epochs, 8 stages, seed 0.

## Repository layout

```
MPADMM-Net/
├── models/
│   ├── dct_poisson.py      # differentiable DCT Poisson solver
│   ├── operators.py        # grad / div / soft-threshold / simplex projection
│   ├── mp_admm_net.py      # MPADMMNet (full network) and ADMMLayer (one stage)
│   ├── unet.py             # U-Net baseline
│   ├── potts_mgnet.py      # PottsMGNet-style multigrid/operator-splitting baseline
│   └── losses.py           # deeply-supervised cross-entropy + Dice metric
├── data/
│   ├── ibsr_loader.py      # IBSR reader, label inference, LOOCV helpers
│   └── datasets.py         # synthetic multi-phase dataset
├── metrics.py              # Dice / IoU / Sen / Spe / HD95 / ASSD + statistics
├── diagnose_ibsr.py        # inspect an IBSR copy before training
├── run_ibsr_experiments.py # leave-one-subject-out experiments + result tables
├── train.py                # train on the synthetic dataset
├── demo.py                 # visualise a trained checkpoint
├── admm_baseline.py        # numpy ADMM baseline on random-blob images
├── clean_baseline.py       # numpy ADMM baseline on structured four-phase images
├── results/                # per-case results the manuscript tables are built from
├── outputs/                # checkpoints / result tables of a fresh run (git-ignored)
├── paper_figs/             # figures generated by _dev/make_bars.py (git-ignored)
├── requirements.txt, LICENSE, .gitignore
├── _dev/
│   ├── merge_revision.py   # per-case CSVs -> merged tables + paired tests + BH
│   ├── verify_stats.py     # released CSV -> Table 3 + BH check (no GPU)
│   ├── make_bars.py        # per-case CSVs -> the grouped-bar figures
│   ├── collect_results.py  # experiment outputs -> paper_data.json (legacy Word build)
│   ├── build_paper.js      # paper_data.json -> docx (legacy, not used for the LaTeX paper)
│   ├── make_paper_figures.py
│   ├── build_fake_ibsr.py  # synthetic IBSR tree for pipeline tests
│   └── test_ibsr_pipeline.py
└── README.md
```

## Installation

```bash
pip install -r requirements.txt     # torch (CUDA build), numpy, scipy, pandas, matplotlib, nibabel
```

`torch` is required for the networks; `diagnose_ibsr.py` and the metrics run on
numpy alone, so a broken torch install never blocks data inspection.  A CPU-only
torch works but is roughly 30x slower per slice than the timings reported in the
paper.

## Quick start (no dataset needed)

```bash
# train the default 4-phase, 8-stage network on synthetic images
python train.py --n-phase 4 --n-stages 8 --epochs 30 --batch-size 8 --image-size 128

# classical-ADMM reference numbers and figures
python admm_baseline.py
python clean_baseline.py
```

## Running on IBSR

### One-click launchers (Windows, recommended)

Four ``.bat`` files sit in the project root. Double-click them in Explorer, or
right-click → *Run* in PyCharm — no run configuration is needed.

| File | What it does | Rough time |
|---|---|---|
| ``run_diagnose.bat`` | Step 1: checks the label mapping, writes ``report.json`` + ``diagnose_ibsr.png`` | < 1 min |
| ``run_smoke_test.bat`` | Step 2: 2 subjects × 2 epochs, 3 methods, end-to-end check | 10–20 min (CPU) |
| ``run_pilot.bat`` | Step 3: 6 subjects × 8 epochs — confirms the models converge before the full run | ~1/10 of the full run |
| ``run_full_experiment.bat`` | Step 4: the real 18-subject LOSO run | tens of hours (CPU) |

Each file has two editable lines at the top:

```bat
if "%PYTHON%"=="" set PYTHON=python      REM or a full path to your interpreter
set IBSR=./data/IBSR_nifti_stripped       REM your data root (forward slashes!)
```

The scripts ``cd`` to their own folder first, so double-clicking works no matter
where the project was unzipped.

**Step 1 — always diagnose first.** IBSR copies differ in their label coding
(and the original annotations absorb sulcal CSF into grey matter), so inspect
your copy before anything else:

```bash
# --root defaults to ./data/IBSR_nifti_stripped, so this alone is enough:
python diagnose_ibsr.py --show 4 --save diagnose.png

# or name the folder explicitly (forward slashes, or double backslashes)
python diagnose_ibsr.py --root ./data/IBSR_nifti_stripped --show 4 --save diagnose.png
```

> **Running from PyCharm.** ``--root`` has a default now: the ``IBSR_ROOT``
> environment variable if it is set, otherwise ``./data/IBSR_nifti_stripped``. So
> you can just press ▶ on ``diagnose_ibsr.py`` with an empty *Parameters* box.
> If your data lives somewhere else, put ``--root F:/your/path`` (forward
> slashes, or double backslashes) under *Run → Edit Configurations →
> Parameters*, and keep *Working directory* pointing at the project root.

This prints, per subject, the codes present in the label volume, their voxel
counts, their mean T1 intensity, and the tissue mapping the loader will infer
(brightest code → WM, then GM, darkest → CSF). The inference is driven by
intensity rather than by hard-coded code numbers, so a reversed label file is
corrected automatically. If you prefer to pin the mapping, pass it explicitly:

```bash
python diagnose_ibsr.py --root ./data/IBSR_nifti_stripped --label-map 3:1,2:2,1:3
```

The spec is a comma separated list of ``CODE:PHASE`` pairs, ``CODE`` being the
integer stored in the ``segTRI`` volume and ``PHASE`` the canonical tissue id
(0 background, 1 CSF, 2 GM, 3 WM). Pass the *same* ``--label-map`` to the
training script so the experiments use it too; with no ``--label-map`` the
mapping is inferred from intensity (which already corrects reversed files).

**Step 2 — run the experiments.** Leave-one-subject-out over all subjects:

```bash
python run_ibsr_experiments.py \
    --root ./data/IBSR_nifti_stripped \
    --out ./outputs/ibsr_loso \
    --methods admm mpadmm unet pottsmgnet \
    --n-stages 8 --epochs 30 --admm-K 2 4 8 16
```

Outputs land in `--out`:

| file | content |
|---|---|
| `results_per_slice.csv` | one row per scored slice |
| `results_per_case.csv` | per-subject means |
| `results_summary.md` / `.tex` | mean ± std tables (Markdown and LaTeX) |
| `stats.json` | parameter counts, timings, paired t-test / Wilcoxon p-values |
| `predictions.png` | qualitative comparison grid |

A fast smoke test (four subjects, few epochs):

```bash
python run_ibsr_experiments.py --root ./data/IBSR_nifti_stripped \
    --out ./outputs/ibsr_smoke --max-subjects 4 --epochs 3 \
    --methods admm mpadmm --admm-K 4
```

## Phase convention and evaluation

Four phases are used throughout:

| phase | tissue | origin in the TRI labels |
|---|---|---|
| 0 | background | extracranial tissue after skull stripping (the TRI annotation also absorbs sulcal CSF here) |
| 1 | CSF | ventricular / deep cerebrospinal fluid |
| 2 | GM | grey matter |
| 3 | WM | white matter |

The brain mask is the labelled region (`seg > 0`); phase 0 is therefore resolved
exactly outside the mask, and Dice / IoU / sensitivity / specificity / HD95 /
ASSD are reported for **CSF, GM and WM**, matching the IBSR literature. Boundary
metrics use the exact Euclidean distance transform and the voxel spacing read
from the NIfTI header, so they are in millimetres.

**Protocol caveat -- read the CSF column with care.** The TRI `CSF` class holds
the ventricular system only (about 1.4e4 voxels, i.e. ~1.3 % of the labelled
volume in this release), and the dark fluid in the sulci is *not* part of it.
An intensity-driven criterion cannot tell sulcal from ventricular CSF, so it
marks all of it as CSF and pays for it in precision.  On the real data the
classical solver predicts a CSF region ~15x the ground truth: sensitivity is
0.57 (most ventricles are found) but Dice collapses to 0.07 and HD95 to ~145 mm.
A discriminative model can learn the convention from the annotations, so the two
families are not penalised equally -- report **GM/WM as the headline
comparison** and keep CSF as a convention-sensitive secondary read-out.  The
effect is reproducible on a controlled four-tissue phantom with

    python _dev/probe_admm_realistic.py

Re-seeding the ADMM phase centroids from the data (k-means instead of
`linspace`) does *not* help: measured on that phantom it scores mean Dice 0.398
against 0.694 for the legacy initialisation, because the flat `1-(f-c)^2`
memberships collapse the centroids during the first sweep.  The legacy scheme
stays the default; `init_method='kmeans'` is kept for ablations only.

Slices whose brain area is below `max(--min-brain-voxels, --min-brain-fraction ×
largest slice)` are dropped, which removes the near-pole slices that contain
almost no tissue.

## Network at a glance

Given a greyscale image f ∈ [0,1]^{H×W}, the network finds N membership
functions u_i satisfying Σ_i u_i = 1 and minimising the convex-relaxed
multi-phase Potts energy

    E(u) = Σ_i ∫ (f − c_i)² u_i dx + β Σ_i ∫ |∇u_i| dx

through K stages of ADMM. In stage k:

1. **u-update** — solves the screened-Poisson system
   (−ρᵏΔ + ηᵏ I) u_i = −μᵏ(f − c_i)² + ρᵏ div(w_i − λ_i/ρᵏ) + ηᵏ v_i − η̃_i
   in closed form via the orthonormal DCT-II.
2. **w-update** — isotropic vector soft-thresholding of ∇u with threshold βᵏ/ρᵏ.
3. **v-update** — Euclidean projection onto the probability simplex.
4. **c-update** — c_i = ⟨v_i, f⟩ / ⟨v_i, 1⟩ with a learned EMA gate αᵏ.
5. **Dual updates** — standard ADMM ascent on λ and η̃.

Each of μᵏ, βᵏ, ρᵏ, ηᵏ is a raw scalar passed through `softplus` (positivity
enforced by construction) and αᵏ through a sigmoid, so no hand-tuning is needed
after training.

## Memory: two crashes, two guards

`run_ibsr_experiments.py` loads every scored slice into RAM (image as float32,
label one-hot as uint8, mask as bool: ~576 KiB per 256x256 slice). Scoring all
18 subjects means ~1900 slices, i.e. ~1.0 GiB of cache on top of torch. If the
machine runs out of free memory *while* loading, numpy dies with a confusing
message that names a tiny array:

```
numpy._core._exceptions._ArrayMemoryError: Unable to allocate 4.00 MiB for an
array with shape (4, 2, 256, 256) and data type float64
```

The 4 MiB is not the problem -- the process had already consumed everything the
OS was willing to give it. That is why the script now measures before it
allocates:

```
[RAM] 18 subjects, up to 1928 slices -> cache would need 1080 MiB;  free physical memory 6100 MiB
[RAM] AUTO-SUBSAMPLE: the cache needs 1080 MiB but only 5200 MiB (free 6100 MiB - 900 MiB headroom)
      is available, so only 96 evenly spaced slices per subject will be used ...
```

What the guard does, in order:

- reads only the NIfTI **headers** of the selected subjects (`plan_subject_slices`),
  so nothing is allocated yet;
- predicts the cache from the real voxel count and the real per-slice byte cost
  (`cached_slice_bytes`), not from a rule of thumb;
- compares it with the *currently free* physical memory minus
  `--ram-headroom-mib` (default 900 MiB, the torch + matplotlib working set);
- `--mem-guard auto` (default) lowers the slice count to the smallest cap that
  fits, `warn` only prints, `strict` aborts with the exact command to use,
  `off` skips the check. The number it settles on is printed, and recorded in
  `stats.json` under `protocol.slices_per_subject_cap` -- quote that number in
  the paper's protocol section.
- every stage then prints the cache size and the **peak** RSS (VmHWM on Linux,
  `GetProcessMemoryInfo` on Windows), so a leak shows up immediately:

```
[RAM] cache  576 MiB for 1928 slices   RSS   1302 MiB   peak RSS   1710 MiB   after MPADMM-Net
```

Install `psutil` to enable the free-memory line (everything else works without
it, the guard just cannot size the machine):

```bash
python -m pip install psutil
```

Two machine-level causes worth ruling out, because they make a 4 MiB allocation
fail when plenty of RAM appears to exist:

```bash
# a 32-bit interpreter has a 2 GB address space no matter how much RAM you have
python -c "import platform,sys; print(platform.architecture()[0], sys.maxsize > 2**32)"
# how much RAM does the box actually have, and how much is free right now
python -c "import psutil; v=psutil.virtual_memory(); print(v.total//2**20, v.available//2**20, 'MiB')"
```

Expected: `64bit True`, then two numbers in MiB. If the first line says `32bit`,
install 64-bit Anaconda -- no flag can work around it. If free memory is small,
close PyCharm itself: its console is a JVM that commonly holds 1-2 GiB, and the
experiment only needs ~1.5 GiB. Running the `.bat` from Explorer (double-click,
no IDE) avoids that overhead entirely.

### The second crash: torch, not numpy (`DefaultCPUAllocator: not enough memory`)

Once the slice cache fits, a *different* failure mode appears, and it is worth
recognising because the log looks unrelated to the cache:

```
File ".../models/operators.py", line 25, in grad
    return torch.stack([dx, dy], dim=-3)
RuntimeError: [enforce fail at alloc_cpu.cpp:117] data. DefaultCPUAllocator:
not enough memory: you tried to allocate 16777216 bytes.
```

The 16 MiB allocation is not the problem -- the process is already at its limit.
An unrolled network keeps **one activation set per stage** alive for the
backward pass, so a K-stage net at batch B on H×W images holds roughly
O(K·B·N·H·W) floats. For K=8, B=8, N=4, 256×256 that is several GiB, which an
8 GB machine does not have left once PyCharm and Windows take their share. The
cache guard cannot see any of it -- it sizes numpy, not torch.

Three mechanisms fix it, all on by default:

- **Gradient checkpointing** (`MPADMMNet(use_checkpoint=True)`): every stage is
  recomputed during the backward pass instead of being stored, so the activation
  footprint becomes O(1) in K at the cost of ~30% more compute. It is sound here
  because each stage is a *stateless* composition of pure operators (gradient,
  soft-threshold, simplex projection, DCT Poisson solve) -- no BatchNorm running
  mean that a recomputation could update twice. Turn it off with
  `--no-checkpoint` only on a machine with plenty of RAM.
- **Smaller batch** (`--batch-size`, default 4): the footprint is linear in the
  batch size. The training guard measures one real full-size training step,
  reads the RSS increase, and lowers the batch until it fits:
  ```
  [train-mem] one full-size training step costs ~430 MiB RSS; free 3122 MiB -
  900 MiB headroom = 2222 MiB budget -> up to 5 slice(s) per batch
  ```
  The probe result, the requested and the used batch size are recorded in
  `stats.json` under `train_memory`.
- **Smaller training window** (`--train-crop 192`): trains on a centred 192×192
  window while inference still scores the full slice -- a ~1.8× cut in
  activation memory. Use it when the two above are not enough.

Each epoch prints its RSS next to the loss, so the trend is visible:

```
    fold1 epoch   5/8  loss=0.4213   RSS 612 MiB peak 704
```

If it still dies, double-click the `.bat` from Explorer rather than running it
inside PyCharm, and re-check the free memory with the one-liner above.

## Building the manuscript

The Word manuscript is generated from the experiment outputs, so its tables
always match the data that was actually produced:

```bash
python _dev/collect_results.py --main outputs/ibsr_loso   # -> _dev/paper_data.json
NODE_PATH=$(npm root -g) node _dev/build_paper.js          # -> MPADMM-Net_Paper.docx
```

`collect_results.py` scans the run for `results_per_case.csv` and `stats.json`
and scans `outputs/ablation_K*/` for the depth ablation, then writes every
number the paper needs into `_dev/paper_data.json` (means, standard deviations,
parameter counts, timings, paired-test p-values). `build_paper.js` (Node plus
the `docx` package) renders that file into `MPADMM-Net_Paper.docx`, including
Tables 1-4 and the two figures. Figure 1 is regenerated by
`_dev/make_paper_figures.py`. Because the tables are read rather than
hard-coded, re-running the two commands above on a different `--main` directory
refreshes the paper automatically; only the qualitative wording of Section 4.5
may then need a manual touch-up.

Every number in the paper is read from `_dev/paper_data.json`, which is
generated from the experiment outputs, so no text has to be edited by hand
when you switch from the controlled phantom to your own IBSR run:

```bash
# 1. run the experiments on real data
python run_ibsr_experiments.py --root ./data/IBSR_nifti_stripped \
    --out ./outputs/ibsr_results --max-subjects 18 --epochs 30 \
    --methods admm mpadmm unet pottsmgnet --admm-K 2 4 8 --n-stages 8

# 2. collect the numbers (skip the phantom ablation directories if you wish)
python _dev/collect_results.py --main outputs/ibsr_results

# 3. rebuild the Word manuscript -- Table 1, Table 2, Table 3, Table 4 and the
#    in-text figures are all re-derived from the collected numbers
NODE_PATH=$(npm root -g) node _dev/build_paper.js
```

`collect_results.py` merges the main LOOCV run with any `outputs/ablation_K*/`
directories (used for the depth ablation) and with `stats.json` (used for the
paired significance tests). Absent directories are skipped rather than fatal,
so you can regenerate the tables from a partial run. The manuscript text is
dataset-neutral except for the dataset description in Section 4.1; when the
IBSR numbers supersede the phantom benchmark, that paragraph and the table
captions are the only prose that needs adjusting.

## Packaging (why the zip can no longer go stale)

A fix once lived in this folder but not in the delivered zip, so the bug came
back on the user's machine. Packing and verification now share one file list:

```bash
python _dev/verify_package.py --list                      # what would be packed
python _dev/verify_package.py --pack ../MPADMM-Net.zip     # build zip + MANIFEST.sha256
python _dev/verify_package.py --check ../MPADMM-Net.zip    # prove they are identical
```

`--check` compares the sha256 of every manifest entry against the zip member and
exits non-zero on any mismatch, listing the offending files. `outputs/` (run
artifacts, regenerated by every run) and the large synthetic fixtures are
excluded on purpose; everything else — code, launchers, docs, figures the paper
embeds (`paper_figs/`), and the manuscript — is in.

## Citation

```bibtex
@article{mpadmmnet2026,
  author  = {Wenxin (AI-generated framework)},
  title   = {{MPADMM-Net}: An Interpretable Deep Unrolling of {ADMM} for
             Multi-Phase Piecewise-Constant Image Segmentation},
  journal = {arXiv preprint},
  year    = {2026},
}
```

Replace the author field with your own name when submitting.

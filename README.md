# SURE: Lying Against the Norm

Official PyTorch implementation of **SURE** (*Subject-Relative Sparse Evidence*) from the AAAI paper:

> **Lying Against the Norm: Deviation-Based Representations for Video-Based Deception Detection**

## Overview

**SURE** models video-based deception as a temporally sparse deviation from each speaker's habitual truthful baseline rather than as absolute appearance cues:

1. **Subject-Relative Representation (`Subject-Z` / `Global-Z` / `Within-Video-Z`)**:
   - Standardizes every local video window against a subject-specific truthful mean and standard deviation estimated from $K$ disjoint truthful clips of the same speaker (`K=3` on MDPE; `K=2` with **reference/target swap** for 100% target coverage on SEUMLD).
   - Provides a reference-free **`Global-Z`** mode (estimated strictly from truthful training clips, used on DOLOS) and **`Within-Video-Z`** / **`none`** ablation modes.
   - All population floor statistics ($\sigma_{\mathrm{global}}$) are estimated strictly from training-split truthful clips with zero validation/test leakage.
2. **Sparse-Evidence Experts**: Constructs local state and temporal-change descriptors $[h_i;\; \Delta h_i;\; |\Delta h_i|;\; 1 - \cos(h_i, h_{i-1})]$ and aggregates only the $k_m = \max(1, \lceil \rho_m N \rceil)$ highest-scoring windows via hard top-$k$ pooling, trained independently with BCE, logit-margin, and pairwise ranking objectives.
3. **Adaptive Multi-Expert Inference (`1 -> 2 -> 4`)**: Combines active experts via inverse-entropy weighting and progressively activates additional experts only for ambiguous clips using validation-calibrated continuation thresholds (supporting both shared validation threshold $\tau$ maximizing $(\mathrm{ACC} + \mathrm{F1})/2$ and optional stage-specific thresholds $\tau_1, \tau_2, \tau_3$).

## Repository Structure

```text
SURE/
├── configs/
│   ├── mdpe.yaml          # MDPE configuration (Subject-Z, K=3, q=[0.80, 0.56])
│   ├── seumld.yaml        # SEUMLD configuration (Subject-Z, K=2, reference_swap=true, q=[0.60, 0.70])
│   ├── dolos.yaml         # DOLOS configuration (Global-Z, bs=48, q=[0.35, 0.05])
│   └── sure_toy.yaml      # Lightweight config for synthetic pipeline verification
├── examples/
│   ├── extractor_manifest.example.jsonl
│   └── manifest.example.jsonl
├── sure/
│   ├── encoder.py         # Frozen InternVideo2 Stage-1 1B visual backbone
│   ├── extract.py         # Dense 8-frame (stride 4) window feature extractor
│   ├── data.py            # Manifest loading, Subject-Z (with reference/target swap), Global-Z, Within-Video-Z
│   ├── model.py           # SparseEvidenceExpert (local transition + hard top-k)
│   ├── losses.py          # BCE + logit margin + pairwise ranking losses
│   ├── cascade.py         # Inverse-entropy fusion and 1 -> 2 -> 4 adaptive cascade
│   ├── metrics.py         # Validation threshold calibration and evaluation metrics
│   ├── engine.py          # Single-expert training and cascade evaluation loops
│   ├── pipeline.py        # End-to-end multi-expert training and calibration pipeline
│   ├── train.py           # CLI entry point for training and evaluation
│   ├── evaluate.py        # CLI entry point for evaluating a saved run
│   └── toy_data.py        # Synthetic data generator for sanity checks
├── tests/                 # Unit tests for Subject-Z, reference swap, Global-Z, model, cascade, extractor
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

## Installation

Python 3.10+ and a CUDA-enabled PyTorch installation are recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# Optional: editable install
pip install -e .
```

## Step 1: Feature Extraction

SURE operates on frozen 1,408-dimensional features extracted from dense 8-frame windows with a 4-frame stride using **InternVideo2 Stage-1 1B** (`InternVideo2-Stage1-1B-224p-f8`). Please obtain the pretrained checkpoint from the official InternVideo2 release; encoder weights are not redistributed here.

1. Decode each video into a directory of image frames (`.jpg`/`.png`) and prepare an extractor manifest (see `examples/extractor_manifest.example.jsonl`):

```json
{"sample_id":"sample_001","subject_id":"subject_001","frame_dir":"frames/sample_001"}
```

2. Run dense window feature extraction:

```bash
python -m sure.extract \
  --manifest path/to/frame_manifest.jsonl \
  --checkpoint path/to/InternVideo2-stage1-1B.pth \
  --output-root features \
  --clip-length 8 \
  --window-stride 4
```

Each saved `.pt` file stores a dictionary containing `features` of shape `[num_windows, 1408]`, along with window frame indices `starts` and `ends`. Pre-extracted `.npy` or raw `[num_windows, D]` `.pt` tensors are also directly supported.

## Step 2: Prepare Dataset Manifest and Reference Protocol

Create a JSONL manifest with one record per video clip (see `examples/manifest.example.jsonl`):

```json
{"sample_id":"ref_001","subject_id":"subject_001","label":0,"split":"reference","feature_path":"features/subject_001/ref_001.pt"}
{"sample_id":"train_001","subject_id":"subject_001","label":1,"split":"train","feature_path":"features/subject_001/train_001.pt"}
{"sample_id":"val_001","subject_id":"subject_001","label":0,"split":"validation","feature_path":"features/subject_001/val_001.pt"}
{"sample_id":"test_001","subject_id":"subject_001","label":1,"split":"test","feature_path":"features/subject_001/test_001.pt"}
```

- `label`: `0` for truthful, `1` for deceptive.
- `split`: one of `reference`, `train`, `validation`, `test`.
- Relative `feature_path` entries are resolved relative to the manifest directory.

### Reference Protocols Across Datasets

- **MDPE (`configs/mdpe.yaml`, `mode: subject_z`, `reference_swap: false`, `K=3`)**: Uses a dedicated truthful enrollment split (`split: "reference"`, strictly disjoint from `train`/`validation`/`test`).
- **SEUMLD (`configs/seumld.yaml`, `mode: subject_z`, `reference_swap: true`, `K=2`)**: Subject-disjoint five-fold protocol with **full-coverage reference/target swapping**. All segments of every test subject remain in `split: "test"` (preserving all 3,224 segments and the exact original class balance for strictly fair comparison against non-reference baselines):
  - For each subject, the first $K=2$ truthful clips form the primary reference set $\mathcal{R}_s^{(1)}$, and the next $K=2$ disjoint truthful clips form the swapped reference set $\mathcal{R}_s^{(2)}$.
  - All target clips outside $\mathcal{R}_s^{(1)}$ are standardized against $\mathcal{R}_s^{(1)}$; when clips inside $\mathcal{R}_s^{(1)}$ are evaluated as targets, they are standardized against $\mathcal{R}_s^{(2)}$, ensuring 100% coverage with zero self-reference leakage.
- **DOLOS (`configs/dolos.yaml`, `mode: global_z`)**: Reference-free fallback computing population truthful statistics strictly from truthful `train` samples (no `reference` split required).
- **Normalization Ablations**: Set `data.subject_z.mode` to `subject_z`, `global_z`, `within_video_z`, or `none`.
- **Stage-Specific Thresholds**: Set `inference.stage_thresholds: true` to calibrate stage-specific thresholds $(\tau_1, \tau_2, \tau_3)$ on the validation split instead of a single shared threshold $\tau$.

## Step 3: Training and Evaluation

Train all four sparse-evidence experts independently, calibrate the `1 -> 2 -> 4` progressive cascade on validation data, and evaluate on the test split:

```bash
# MDPE (Subject-Z, K=3)
python -m sure.train \
  --config configs/mdpe.yaml \
  --manifest path/to/mdpe_manifest.jsonl \
  --output runs/sure_mdpe

# SEUMLD (Subject-Z, K=2 with full-coverage reference/target swap, per fold)
python -m sure.train \
  --config configs/seumld.yaml \
  --manifest path/to/seumld_fold1_manifest.jsonl \
  --output runs/sure_seumld_fold1

# DOLOS (Global-Z, per fold)
python -m sure.train \
  --config configs/dolos.yaml \
  --manifest path/to/dolos_fold1_manifest.jsonl \
  --output runs/sure_dolos_fold1
```

Evaluate a previously trained run on a manifest:

```bash
python -m sure.evaluate \
  --run-dir runs/sure_mdpe \
  --manifest path/to/mdpe_manifest.jsonl
```

Saved run outputs include per-expert checkpoints (`checkpoints/expert_{1..4}.pt`), validation-calibrated cascade parameters (`calibration.json`), test predictions (`test_predictions.json`), resolved configuration (`resolved_config.json`), and a summary JSON (`summary.json`).

## Quick Sanity Check

Verify the full pipeline end-to-end on synthetic data (no external datasets or checkpoints required):

```bash
# Run unit tests
pytest -q

# Generate synthetic dataset, train, and evaluate
python -m sure.toy_data --output toy_workspace
python -m sure.train \
  --config configs/sure_toy.yaml \
  --manifest toy_workspace/manifest.jsonl \
  --output toy_workspace/run
python -m sure.evaluate \
  --run-dir toy_workspace/run \
  --manifest toy_workspace/manifest.jsonl
```

## Citation

If you find this repository helpful in your research, please cite our paper:

```bibtex
@inproceedings{jiang2027sure,
  title     = {Lying Against the Norm: Deviation-Based Representations for Video-Based Deception Detection},
  author    = {Jiang, Peiyuan and Liu, Yao and Li, Hao and Jiang, Hao and others},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```

## Acknowledgements

We thank the authors of [InternVideo2](https://github.com/OpenGVLab/InternVideo) and the creators of the MDPE, SEUMLD, and DOLOS benchmarks for making their pretrained weights and datasets available to the research community.

## License

This project is released under the [MIT License](LICENSE).

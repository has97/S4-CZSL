# S4-CZSL: Single-Source Stylistic Shift for Compositional Zero-Shot Learning

Official PyTorch implementation of **ComposDG** for **S4-CZSL: Single-Source Stylistic Shift for Compositional Zero-Shot Learning**.

## Overview

**ComposDG** is a parameter-efficient framework built atop a frozen CLIP ViT backbone that jointly generalizes to **unseen attribute–object compositions** and **unseen rendering styles** (Natural, Painting, Cartoon) from a single labeled source domain. It integrates four tightly coupled modules:

1. **Role-Specific Query Tokens** (`models/compos_dg.py`): Two learnable tokens ($\mathbf{Q}_a, \mathbf{Q}_o$) concatenated with image patches before all ViT blocks to explicitly disentangle attribute and object visual evidence.
2. **Superclass-Guided Contrastive Regularization** (`data/superclasses.py`, `models/compos_dg.py`): Fixed LLM-derived semantic superclasses anchor attribute and object primitive representations via supervised contrastive regularization.
3. **Asymmetric Relational Prompt Mixer (RPM)** (`models/rpm.py`): Direction-specific bipartite message passing ($\mathcal{A} \leftarrow \mathcal{O}$ and $\mathcal{O} \leftarrow \mathcal{A}$) over observed training co-occurrences.
4. **FFT-FiLM** (`models/fft_film.py`): Instance-level 2-D Fourier spectral descriptors extracted from patch features modulate text embeddings via gated Feature-wise Linear Modulation for style-calibrated cross-modal scoring.

## Repository Structure

```text
S4-CZSL/
├── configs/
│   ├── utzappos.yaml          # UT-Zappos (ViT-L/14) hyperparameters
│   └── mitstates.yaml         # MIT-States (ViT-L/14) hyperparameters
├── clip_modules/              # Frozen CLIP ViT backbone, tokenizer, and text encoder
├── data/
│   ├── dataset.py             # CompositionDataset with stylistic domain switching
│   ├── superclasses.py        # Semantic superclass mappings for UT-Zappos & MIT-States
│   └── feasibility/           # Open-world feasibility scores
├── models/
│   ├── adapter.py             # Intra-layer bottleneck VisualAdapter
│   ├── rpm.py                 # Asymmetric RelationalPromptMixer
│   ├── fft_film.py            # FFT spectral descriptor + FFTFiLM modulation
│   ├── compos_dg.py           # Unified ComposDG model
│   └── evaluator.py           # Closed-World and Open-World CZSL evaluator
├── utils/
│   ├── config.py              # YAML + CLI argument handling
│   ├── checkpoint.py          # Strict checkpoint save/load utilities
│   └── distributed.py         # Seeding and DDP helpers
├── tools/
│   ├── generate_stylized_domains.py  # Generates Painting & Cartoon domain images via Qwen-Image-Edit
│   └── tabulate_results.py           # Aggregates JSON metrics into summary CSV tables
├── scripts/
│   ├── generate_domains.sh           # End-to-end stylized domain generation script
│   └── train_eval.sh                 # Single-source train + cross-domain CW/OW evaluation
├── train.py
└── eval.py
```

## Environment Setup

```bash
conda create -n s4-czsl python=3.10 -y
conda activate s4-czsl
pip install -r requirements.txt
```

Download the pretrained OpenAI CLIP `ViT-L/14` checkpoint (`ViT-L-14.pt`) and set `model.clip_arch` in `configs/utzappos.yaml` and `configs/mitstates.yaml` (or override it at runtime via `--clip_arch /path/to/ViT-L-14.pt`).

## Dataset Preparation

Organize UT-Zappos and MIT-States under a common `<DATA_ROOT>` directory and set `experiment.data_root` in `configs/*.yaml` (or pass `--data_root /path/to/datasets`):

```text
<DATA_ROOT>/
├── ut-zap50k/
│   ├── compositional-split-natural/
│   ├── metadata_compositional-split-natural.t7
│   ├── images/                # Natural
│   ├── images_painting_new/   # Painting
│   └── images_cartoon_new/    # Cartoon
└── mit-states/
    ├── compositional-split-natural/
    ├── metadata_compositional-split-natural.t7
    ├── images/                # Natural
    ├── images_painting_new/   # Painting
    └── images_cartoon_new/    # Cartoon
```

### Generating Stylized Domains (Painting & Cartoon)

To synthesize the `images_painting_new/` and `images_cartoon_new/` domains from the natural `images/` folder using `QwenImageEditPipeline` (`ovedrive/qwen-image-edit-4bit`, requires `diffusers` with Qwen-Image-Edit support):

```bash
# Generate both Painting and Cartoon domains for UT-Zappos
bash scripts/generate_domains.sh utzappos /path/to/datasets all

# Generate both Painting and Cartoon domains for MIT-States
bash scripts/generate_domains.sh mitstates /path/to/datasets all

# Optional: generate a single style or shard across multiple GPUs
bash scripts/generate_domains.sh mitstates /path/to/datasets cartoon --num_shards 4 --shard_index 0
```

## Training & Evaluation

### End-to-End Bash Script (Train + Cross-Domain CW & OW Evaluation)

Run `scripts/train_eval.sh <config> <source_domain> [output_dir] [mode]`, where `<source_domain>` is `natural`, `painting`, or `cartoon`:

```bash
# UT-Zappos: train on each source domain and evaluate across all 3 target domains (CW & OW)
for DOMAIN in natural painting cartoon; do
  bash scripts/train_eval.sh configs/utzappos.yaml "$DOMAIN" outputs
done

# MIT-States: train on each source domain and evaluate across all 3 target domains (CW & OW)
for DOMAIN in natural painting cartoon; do
  bash scripts/train_eval.sh configs/mitstates.yaml "$DOMAIN" outputs
done
```

You can also run training or evaluation separately using the `mode` argument (`train`, `eval`, or `train_eval`):

```bash
# Training only
bash scripts/train_eval.sh configs/mitstates.yaml natural outputs train

# Evaluation only (uses outputs/mitstates-natural/ckpt_best_auc.pt)
bash scripts/train_eval.sh configs/mitstates.yaml natural outputs eval
```

### Direct Python Execution

```bash
# Train a single source model
python train.py \
  --config configs/mitstates.yaml \
  --source_domain natural \
  --output_dir outputs \
  --name mitstates-natural

# Closed-World evaluation on a target domain
python eval.py \
  --config configs/mitstates.yaml \
  --source_domain natural \
  --target_domain painting \
  --checkpoint outputs/mitstates-natural/ckpt_best_auc.pt \
  --results_file outputs/mitstates-natural/results/cw_natural_to_painting.json

# Open-World evaluation on a target domain
python eval.py \
  --config configs/mitstates.yaml \
  --source_domain natural \
  --target_domain painting \
  --checkpoint outputs/mitstates-natural/ckpt_best_auc.pt \
  --open_world \
  --results_file outputs/mitstates-natural/results/ow_natural_to_painting.json
```

### Tabulating Results

```bash
python tools/tabulate_results.py outputs --output outputs/all_results.csv
```

## Citation

```bibtex
@inproceedings{hassan2026s4czsl,
  title     = {S4-CZSL: Single-Source Stylistic Shift for Compositional Zero-Shot Learning},
  author    = {Mohamad Hassan N C and Akhil Vasim and Murshid Aalam N C and Sankha Subhra Mullick and Muhammad Haris Khan and Subhasis Chaudhuri and Biplab Banerjee},
  year      = {2026}
}
```

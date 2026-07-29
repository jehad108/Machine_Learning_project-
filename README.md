# Bangla Multimodal Fake News: Robustness Benchmark

See [pipeline.sty](pipeline.sty) for the research design and [implementation.md](implementation.md) for the full engineering plan this code follows.

## Setup

```bash
pip install -r requirements.txt
```

## Pipeline order

```bash
# Phase 0 - EDA (after placing raw CSV + images under data/raw/<source>/)
python -m src.data.audit --source multibanfakedetect
python -m src.data.audit --source banfakemm

# Freeze train/val/test splits BEFORE noise injection (Section 3)
python -m src.data.unify_schema assign-splits --source multibanfakedetect
python -m src.data.unify_schema assign-splits --source banfakemm

# Phase 1 - noise injection (train split of MultiBanFakeDetect only)
python -m src.data.noise_injection \
  --input_csv data/raw/multibanfakedetect/metadata_with_splits.csv \
  --output_dir data/interim/multibanfakedetect_noisy --rate 0.3

# Phase 2 - unify to shared schema + processed parquet/images
python -m src.data.unify_schema unify --source multibanfakedetect \
  --input_csv data/interim/multibanfakedetect_noisy/metadata_noisy.csv
python -m src.data.unify_schema unify --source banfakemm \
  --input_csv data/raw/banfakemm/metadata_with_splits.csv

# Phase 3 - training
python -m src.train.train_baseline --config configs/baseline.yaml   # CPU only
python -m src.train.train_proposed --config configs/proposed.yaml   # GPU

# Phase 4 - generalization gap analysis
python -m src.eval.evaluate --model_config configs/proposed.yaml \
  --checkpoint experiments/proposed_cross_attention_v1/best_model.pt \
  --indomain_processed_dir data/processed/multibanfakedetect \
  --adversarial_processed_dir data/processed/banfakemm

# Phase 5 - adversarial fine-tuning
python -m src.train.finetune_adversarial --config configs/finetune.yaml

# re-run Phase 4's evaluate.py against the fine-tuned checkpoint to measure recovery

# Phase 6 - XAI
python -m src.xai.shap_text --model_config configs/proposed.yaml \
  --checkpoint experiments/finetune_adversarial_v1/best_model.pt \
  --processed_dir data/processed/banfakemm
python -m src.xai.gradcam_image --model_config configs/proposed.yaml \
  --checkpoint experiments/finetune_adversarial_v1/best_model.pt \
  --processed_dir data/processed/banfakemm
```

## Status

Full scaffolding + working code for every phase is implemented and import/forward-pass tested with dummy tensors. **No raw data has been placed under `data/raw/` yet** — download `MultiBanFakeDetect` (Kaggle) and `BanFakeMM` (Mendeley) into `data/raw/multibanfakedetect/` and `data/raw/banfakemm/` respectively (each needs a `metadata.csv` with at least `id,text,image_path,label` columns) before Phase 0 can run for real.

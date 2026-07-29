# Implementation Plan — Multimodal Robustness Benchmark on Noise-Injected Bangla Fake News

Companion engineering plan for [pipeline.sty](pipeline.sty). That file defines *what* the project studies and why; this file defines *how* to build it — repo layout, environment, per-phase tasks, data schema, model code, and a 4-person work split.

## 1. Repository Structure

```
ML_project/
├── data/
│   ├── raw/
│   │   ├── multibanfakedetect/        # untouched Kaggle download
│   │   └── banfakemm/                 # untouched Mendeley download
│   ├── interim/
│   │   ├── multibanfakedetect_noisy/  # after Phase 1 noise injection
│   │   └── ...
│   └── processed/
│       ├── multibanfakedetect/        # unified schema, train/val/test parquet + images
│       └── banfakemm/
├── src/
│   ├── data/
│   │   ├── audit.py                   # Phase 0 EDA
│   │   ├── noise_injection.py         # Phase 1
│   │   ├── unify_schema.py            # Phase 2
│   │   └── dataset.py                 # PyTorch Dataset/Dataloader classes
│   ├── models/
│   │   ├── classical_baseline.py      # TF-IDF/handcrafted + sklearn/xgboost
│   │   ├── text_encoder.py            # BanglaBERT wrapper
│   │   ├── vision_encoder.py          # CNN/ViT backbone wrapper
│   │   ├── fusion.py                  # cross-modal attention module
│   │   └── classifier.py              # full model assembling encoders + fusion + head
│   ├── train/
│   │   ├── train_baseline.py          # Phase 3 classical ML
│   │   ├── train_proposed.py          # Phase 3 cross-modal model
│   │   └── finetune_adversarial.py    # Phase 5
│   ├── eval/
│   │   ├── evaluate.py                # Phase 4 + Phase 5 metrics, gap computation
│   │   └── metrics.py
│   ├── xai/
│   │   ├── shap_text.py               # Phase 6
│   │   └── gradcam_image.py           # Phase 6
│   └── utils/
│       ├── config.py                  # seeds, paths, hyperparameters via YAML
│       └── logging.py
├── configs/
│   ├── baseline.yaml
│   ├── proposed.yaml
│   └── finetune.yaml
├── notebooks/                         # exploratory only, not for pipeline logic
├── experiments/                       # per-run outputs: checkpoints, logs, metrics.json
├── reports/
│   ├── literature_review.md
│   ├── architecture_blueprint.md
│   └── generalization_gap_report.md
├── requirements.txt / environment.yml
└── implementation.md                  # this file
```

Rule: nothing in `src/` reads paths directly — everything goes through `configs/*.yaml` + `utils/config.py`, so paths/hyperparameters aren't hardcoded across four people's machines.

## 2. Environment & Reproducibility

- Python 3.10+, PyTorch (CUDA if available, else CPU fallback documented).
- Core libs: `transformers`, `torch`, `scikit-learn`, `xgboost`, `lightgbm`, `catboost`, `shap`, `grad-cam` (pytorch-grad-cam), `pandas`, `albumentations` (image noise/augmentation), `nlpaug` or custom rules (Bangla text noise), `pyarrow` (parquet).
- Fix seeds (Python/NumPy/Torch) in `utils/config.py::set_seed()`; log seed + config hash with every run in `experiments/<run_id>/config.yaml`.
- Track experiments minimally via a flat `experiments/<run_id>/metrics.json` (accuracy, F1, AUC, gap) — avoid heavyweight tracking infra unless the team already uses W&B/MLflow.

### 2.1 Kaggle Free-Tier Compute Budget (2× T4, 16 GB each)

Since the team is training on Kaggle's free GPU tier, the pipeline should be designed around these constraints rather than discovered the hard way mid-training:

- **Session limits**: Kaggle free tier gives ~30 GPU-hours/week and a 12-hour hard wall-clock cap per session (auto-shutdown, no resume). Every `train_*.py` script must checkpoint every N steps/epochs to `experiments/<run_id>/` and support `--resume_from_checkpoint`, since a run can be killed mid-epoch.
- **Two T4s, no NVLink**: The 2×T4 setup gives 2 separate 16 GB pools connected over PCIe, not a single 32 GB pool. Prefer `torch.nn.DataParallel` (simplest, works fine at this scale) or `accelerate` with `device_map` only if the model doesn't fit on one T4 alone — BanglaBERT-base + ResNet-50 comfortably fits on a single T4, so the second GPU is mainly useful for larger batch sizes via data parallelism, not model parallelism.
- **Mixed precision is mandatory, not optional**: T4s have Tensor Cores that give a real speedup with `torch.cuda.amp` / `fp16` (T4 does not support `bf16` natively — use `fp16` with `GradScaler`, not `bf16`). This roughly doubles usable batch size and halves step time.
- **Memory-saving levers, in order of first resort**: (1) mixed precision, (2) gradient accumulation (simulate larger batch without more VRAM), (3) gradient checkpointing on the BanglaBERT encoder (`model.gradient_checkpointing_enable()`), (4) freeze BanglaBERT's lower 6–8 layers and only fine-tune the top layers + a LoRA/adapter head if full fine-tuning OOMs or eats too much of the weekly quota.
- **Practical starting config**: batch size 8–16 per GPU with fp16 + gradient accumulation of 2–4 (effective batch 32–64), 224×224 images, ResNet-50 over ViT-B/16 first (ViT needs more memory and attention-rollout for Grad-CAM is more finicky — keep as the stretch goal from Section 8).
- **Classical baselines (Phase 3) run on CPU** in the same Kaggle session without touching the GPU quota at all — schedule them first or in parallel notebooks so GPU hours are reserved for BanglaBERT/ResNet training and Phase 5 fine-tuning.
- **SHAP is the most compute-heavy XAI step** (KernelExplainer is exponential in the worst case for text); use the `Partition` explainer or a sampled/small background set (e.g. 50–100 instances) restricted to the Phase 6 case-study subset rather than the full test set, or it alone can burn a session.

## 3. Unified Data Schema (Phase 2 target)

| field | type | notes |
|---|---|---|
| `id` | str | `{source}_{orig_id}` |
| `text` | str | normalized Bangla text |
| `image_path` | str | relative path under `data/processed/<source>/images/` |
| `label` | int | 0=real, 1=fake |
| `source` | str | `multibanfakedetect` \| `banfakemm` |
| `is_noisy` | bool | true for injected-noise samples (Phase 1) |
| `split` | str | `train` \| `val` \| `test`, assigned **before** noise injection |

Splits are computed once per source dataset and frozen to a CSV of `id → split` so noise injection, preprocessing, and later re-runs never reshuffle membership.

## 4. Phase-by-Phase Implementation Tasks

### Phase 0 — Data Audit & EDA (`src/data/audit.py`)
- Class balance, text length histogram, image resolution/format distribution, duplicate detection (perceptual hash for images, MinHash/SimHash for text) within and across the two datasets.
- Output: `reports/eda_summary.md` + plots in `experiments/eda/`.

### Phase 1 — Noise Injection (`src/data/noise_injection.py`)
- Text noise: keyboard-typo simulation, diacritic (matra) dropping, random Banglish code-mixing insertion, punctuation corruption. Parametrize noise rate (e.g., 10/30/50%) for later ablation.
- Image noise: JPEG compression artifacts, Gaussian blur, random occlusion patches, brightness/contrast shift — via `albumentations`.
- Apply **only** to `MultiBanFakeDetect` training rows initially; keep an untouched clean copy for a no-noise ablation baseline.
- Output written to `data/interim/multibanfakedetect_noisy/` with `is_noisy=True`.
- See Section 9.1 for the Bangla-specific noise-simulation methodology this design follows (word corruption rate parametrization, keyboard-proximity/*juktakkhar* rules).

### Phase 2 — Preprocessing (`src/data/unify_schema.py`)
- Bangla text: normalize Unicode (NFC), strip control chars, sentence/word tokenize for classical baseline; leave raw-but-normalized text for the transformer tokenizer.
- Images: resize to encoder's expected input (e.g., 224×224), normalize per backbone's stats.
- Write both datasets to `data/processed/<source>/{train,val,test}.parquet` + image folders, matching the unified schema.

### Phase 3 — Initial Training
- `train_baseline.py`: TF-IDF (word + char n-gram) and/or handcrafted stylometric features (text) + pretrained-CNN pooled features or color/edge histograms (image) → concatenation → a **suite** of classical ML algorithms rather than a single model, so Phase 4's gap analysis has more than one baseline to compare against the proposed architecture:
  - **Linear/probabilistic**: Logistic Regression, Multinomial/Gaussian Naive Bayes (fast, strong text-only reference), Linear SVM (`sklearn.svm.LinearSVC` or `SVC` with RBF kernel for the fused feature vector).
  - **Instance-based**: k-Nearest Neighbors (cheap sanity-check baseline).
  - **Tree ensembles**: Random Forest, XGBoost, and optionally LightGBM/CatBoost (both handle the sparse TF-IDF + dense image-feature concatenation well and train fast on CPU, which matters under the Kaggle GPU budget in Section 2.1).
  - **Meta-ensembles**: a soft-voting or stacking classifier (`sklearn.ensemble.VotingClassifier` / `StackingClassifier`) combining the best 2–3 of the above, reported alongside the individual models — this is often the strongest "classical" number and gives Phase 6 a natural non-neural comparison point for interpretability (e.g. Naive Bayes / Logistic Regression coefficients or SHAP's `LinearExplainer`/`TreeExplainer` are cheap and exact, unlike the neural model's `KernelExplainer` path).
  - Grid-search or randomized-search light hyperparameters via `sklearn.model_selection` for all of the above; log each model's config + metrics separately under `experiments/<run_id>/baseline_<model_name>/`.
- `train_proposed.py`: cross-modal attention model (Section 6), trained on noise-injected `MultiBanFakeDetect` train split, validated on its val split, early stopping on val Macro-F1.
- Both save checkpoints/artifacts to `experiments/<run_id>/`.
- See Section 9 for the specific papers backing the noise-injection, cross-modal fusion, and classical-baseline choices in this phase.

### Phase 4 — Generalization Gap Analysis (`src/eval/evaluate.py`)
- Run both trained models (baseline + proposed) on:
  1. `MultiBanFakeDetect` test (noisy, in-domain)
  2. `BanFakeMM` test (adversarial, zero-shot)
- Compute Accuracy/Macro-F1/Precision/Recall/ROC-AUC for each, then `gap = metric_indomain − metric_adversarial`.
- Output: `reports/generalization_gap_report.md` with a comparison table (baseline vs proposed, before fine-tuning).

### Phase 5 — Adversarial Fine-Tuning (`src/train/finetune_adversarial.py`)
- Load Phase 3 proposed-model checkpoint, fine-tune on `BanFakeMM` train split (lower LR, few epochs, optionally freeze lower encoder layers first).
- Re-run Phase 4's evaluation script on both test sets to measure recovery vs the pre-fine-tune gap.
- See Section 9.3 for the domain-adaptation/cross-domain generalization literature motivating this recovery step and how "generalization gap" is measured elsewhere.

### Phase 6 — XAI & Forensics
- `shap_text.py`: SHAP (KernelExplainer or Partition explainer for transformers) on the text encoder path; surface top contributing tokens per prediction.
- `gradcam_image.py`: Grad-CAM on the vision backbone's last conv block (or attention rollout if a ViT is used); overlay heatmaps.
- Select representative cases: correct/incorrect × in-domain/adversarial, to visually explain *why* the generalization gap occurs.
- Output: `reports/xai_case_studies.md` with paired token-importance + heatmap figures.
- See Section 9.4 for the SHAP/Grad-CAM source papers and a multimodal fake-news-specific precedent for this exact XAI setup.

## 5. Cross-Modal Attention Architecture (implementation notes)

Matches the blueprint requested in `pipeline.sty`:

- **Text encoder**: `sagorsarker/bangla-bert-base` or `csebuetnlp/banglabert` (BanglaBERT, Bhattacharjee et al. 2022 — Section 9.2) via `transformers.AutoModel`; output token embeddings `T ∈ R^(seq_len × d)`.
- **Vision encoder**: ResNet-50 (ImageNet-pretrained) or a ViT-B/16, chosen so `pytorch-grad-cam` has a clean conv target layer (ResNet is simpler for Grad-CAM; ViT needs attention-rollout instead). Output patch/region embeddings `V ∈ R^(num_regions × d')`.
- **Projection**: linear layers projecting `T` and `V` to a shared dimension `d_model`.
- **Fusion (bidirectional cross-attention)**:
  - Text→Image: text tokens as queries, image regions as keys/values → `Attn(T·Wq, V·Wk, V·Wv)`, producing image-grounded text representation.
  - Image→Text: image regions as queries, text tokens as keys/values → producing text-grounded image representation.
  - Concatenate the pooled (CLS or mean) outputs of both directions → MLP classification head → sigmoid/softmax over {real, fake}.
- Implementation lives in `src/models/fusion.py` (attention module) and `src/models/classifier.py` (assembly). Keep encoders swappable via config so the classical baseline and ablations (text-only, image-only) reuse the same `Dataset`/training loop.

## 6. Suggested 4-Person Work Split

| Member | Owns |
|---|---|
| A | Phase 0–1: data audit, noise injection, dataset documentation |
| B | Phase 2: preprocessing pipeline, unified schema, Dataset/Dataloader classes |
| C | Phase 3 + 5: classical baseline, proposed model implementation, training loops, fine-tuning |
| D | Phase 4 + 6: evaluation harness, generalization-gap reporting, SHAP/Grad-CAM, report writing |

All four converge on Phase 6 case-study selection and the final report, since interpreting *why* the gap exists needs input from whoever built the data (A/B) and whoever built the model (C).

## 7. Milestones

1. **M1** — Phase 0–2 complete: unified processed datasets, EDA report, noise-injection ablation set ready.
2. **M2** — Phase 3 complete: baseline + proposed model trained and checkpointed on in-domain data.
3. **M3** — Phase 4 complete: generalization-gap table produced (this is the paper's core empirical claim).
4. **M4** — Phase 5 complete: fine-tuned model + recovery numbers.
5. **M5** — Phase 6 + final report: XAI case studies, literature review, architecture write-up assembled into the final submission.

## 8. Open Decisions to Confirm Before Coding

- Exact noise rates/types to use for Phase 1 (start with 3 levels for an ablation, or one fixed "realistic" level?).
- Vision backbone choice: ResNet-50 (simpler Grad-CAM) vs ViT (stronger features, needs attention-rollout) — recommend ResNet-50 first for a working Grad-CAM pipeline, ViT as a stretch goal.
- Compute budget/GPU availability, since this determines whether BanglaBERT is fully fine-tuned or used with frozen lower layers + adapter/LoRA.

## 9. Literature Foundations & Reference Papers

Curated papers backing each phase's methodology. `MultiBanFakeDetect` links its own source paper/dataset since exact preprocessing conventions (schema, label balance, source directory structure) should match the original release. **Note on `BanFakeMM`**: a public dataset under this exact name could not be independently verified during this search — if it's a course-provided or team-collected resource, add its actual source link here once confirmed; if it needs to be substituted, `MMFakeBench` and `MiRAGeNews` (Section 9.3 area) are close public analogues for "AI-generated adversarial multimodal fake news."

### 9.1 Noise Injection & Bangla Robustness
- **Beyond Clean Text: Evaluating Encoder and Decoder Robustness for Bangla Event Detection in Noisy Text** (2026) — https://arxiv.org/pdf/2606.30914
  Directly motivates Phase 1: proposes a parametrized Word Corruption Rate (10/20/30/40%) for simulating realistic Bangla keyboard-proximity, phonetic-substitution, and *juktakkhar* (conjunct-consonant) typos, and studies how encoder/decoder models degrade as corruption increases — the same ablation-by-noise-level design this project's Phase 1 uses.
- **Gradient Masters at BLP-2025 Task 1: Ensemble-Based Adversarial Training for Bengali Hate Speech Detection** (2025) — https://arxiv.org/pdf/2511.18324
  Justifies pairing noise injection with lightweight rule-based normalization for Bangla social text (mixed scripts, transliteration, typos), relevant to the Phase 2 preprocessing step that runs right after noise injection.
- **Noisy Text Data: Achilles' Heel of BERT** (2020) — https://arxiv.org/pdf/2003.12932
  General (non-Bangla) evidence that BERT-family encoders degrade sharply under character-level text noise — supports the project's premise that a noise-injection ablation is a meaningful stress test rather than a formality.

### 9.2 Bangla Text Encoder & Multimodal Cross-Attention Fusion
- **BanglaBERT: Language Model Pretraining and Benchmarks for Low-Resource Language Understanding Evaluation in Bangla** (Bhattacharjee et al., NAACL Findings 2022) — https://aclanthology.org/2022.findings-naacl.98/ (arXiv mirror: https://arxiv.org/pdf/2101.00204)
  Source paper for the `text_encoder.py` backbone; pretrained on 27.5 GB of crawled Bangla text and state-of-the-art on the Bangla Language Understanding Benchmark (BLUB), justifying it over multilingual mBERT/XLM-R for this task.
- **Multimodal Fusion with Co-Attention Networks for Fake News Detection (MCAN)** (Wu et al., ACL-IJCNLP Findings 2021) — https://aclanthology.org/2021.findings-acl.226/
  Direct precedent for the bidirectional text↔image cross-attention design in `fusion.py`: MCAN alternates text-guides-image and image-guides-text co-attention layers to model inter-modal dependencies rather than simply concatenating unimodal features, which is exactly the fusion logic described in Section 5.
- **MultiBanFakeDetect: Integrating Advanced Fusion Techniques for Multimodal Detection of Bangla Fake News in Under-Resourced Contexts** — ScienceDirect: https://www.sciencedirect.com/science/article/pii/S2667096825000291 · Dataset: https://data.mendeley.com/datasets/k5pbz9795f/1
  The dataset's own paper; benchmarks Early/Late/Intermediate fusion of DenseNet-169 + mBERT (79.69% accuracy for early fusion vs 73.13% text-only), giving a documented lower bound the proposed cross-modal-attention model should beat.

### 9.3 Adversarial Fine-Tuning & Generalization Gap
- **Evaluating Generalizability of Fine-Tuned Models for Fake News Detection** (2022) — https://arxiv.org/pdf/2205.07154
  Studies exactly the phenomenon Phase 4/5 targets: fine-tuned fake-news models trained on one distribution generalize poorly to a related-but-unseen one, framed as concept drift; motivates measuring and then explicitly trying to recover the gap via fine-tuning rather than assuming it away.
- **Emotion-Guided Cross-Domain Fake News Detection using Adversarial Domain Adaptation** (2022) — https://arxiv.org/pdf/2211.13718
  Frames the human-written → AI-generated/adversarial transfer as a domain-shift problem and evaluates adaptation strategies, directly analogous to this project's `MultiBanFakeDetect → BanFakeMM` transfer setup.
- **MiRAGeNews: Multimodal Realistic AI-Generated News Detection** (2024) — https://arxiv.org/pdf/2410.09045
  Close public analogue to the project's "sophisticated AI-generated adversarial attack" framing (Midjourney-generated fake images + GPT-4 captions vs real image-caption pairs), useful as a reference point if `BanFakeMM`'s exact construction needs a comparable methodology to cite.

### 9.4 Explainable AI / Forensics (SHAP + Grad-CAM)
- **Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization** (Selvaraju et al., ICCV 2017) — https://arxiv.org/abs/1610.02391
  Foundational method for `gradcam_image.py`; gradient-weighted class-activation maps on the last conv block, exactly the technique specified for the ResNet-50 vision backbone in Section 5 (ViT would need attention-rollout instead, as already noted in Section 8).
- **Pretrained Transformers for Multimodal Fake News Detection: Explainability using SHAP for Contributions from Text, Image, and Image Captions** (2025) — https://www.sciencedirect.com/science/article/abs/pii/S0952197625026211
  Closest direct precedent for this project's Phase 6: applies SHAP to a BERT+ViT multimodal fake-news model to attribute predictions across text and image modalities — the same pairing of transformer text encoder + vision backbone + SHAP this project uses.
- **Trust-Oriented Explainable AI for Fake News Detection** (2026) — https://arxiv.org/html/2603.11778
  Comparative study of SHAP vs LIME vs Integrated Gradients specifically for fake-news classifiers, including computational-cost tradeoffs — useful for justifying the choice of SHAP variant (Partition vs KernelExplainer) under the Kaggle compute budget in Section 2.1.

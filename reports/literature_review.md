# Literature Review — Multimodal Robustness Benchmark on Noise-Injected Bangla Fake News

Curated from [implementation.md](../implementation.md) Section 9. Each paper is tied to the specific workflow phase it justifies.

## Noise Injection & Bangla Robustness (Phase 1)

- **Beyond Clean Text: Evaluating Encoder and Decoder Robustness for Bangla Event Detection in Noisy Text** (2026) — https://arxiv.org/pdf/2606.30914
  Proposes a parametrized Word Corruption Rate (10/20/30/40%) for simulating Bangla keyboard-proximity, phonetic-substitution, and *juktakkhar* typos — the same ablation-by-noise-level design used in `src/data/noise_injection.py`.
- **Gradient Masters at BLP-2025 Task 1: Ensemble-Based Adversarial Training for Bengali Hate Speech Detection** (2025) — https://arxiv.org/pdf/2511.18324
  Justifies pairing noise injection with lightweight rule-based normalization for Bangla social text, relevant to Phase 2 preprocessing.
- **Noisy Text Data: Achilles' Heel of BERT** (2020) — https://arxiv.org/pdf/2003.12932
  Evidence that BERT-family encoders degrade sharply under character-level noise, supporting the premise that noise injection is a meaningful stress test.

## Bangla Text Encoder & Cross-Modal Fusion (Phase 3, architecture)

- **BanglaBERT** (Bhattacharjee et al., NAACL Findings 2022) — https://aclanthology.org/2022.findings-naacl.98/
  Source paper for `src/models/text_encoder.py`'s backbone; state of the art on the Bangla Language Understanding Benchmark, justifying it over multilingual mBERT/XLM-R.
- **MCAN: Multimodal Fusion with Co-Attention Networks for Fake News Detection** (Wu et al., ACL-IJCNLP Findings 2021) — https://aclanthology.org/2021.findings-acl.226/
  Direct precedent for the bidirectional text↔image cross-attention design in `src/models/fusion.py`.
- **MultiBanFakeDetect dataset paper** — https://www.sciencedirect.com/science/article/pii/S2667096825000291
  Benchmarks Early/Late/Intermediate fusion of DenseNet-169 + mBERT (79.69% accuracy, early fusion), giving a documented lower bound the proposed model should beat.

## Adversarial Fine-Tuning & Generalization Gap (Phases 4–5)

- **Evaluating Generalizability of Fine-Tuned Models for Fake News Detection** (2022) — https://arxiv.org/pdf/2205.07154
  Studies the exact phenomenon Phase 4/5 target: models trained on one distribution generalize poorly to a related-but-unseen one.
- **Emotion-Guided Cross-Domain Fake News Detection using Adversarial Domain Adaptation** (2022) — https://arxiv.org/pdf/2211.13718
  Frames human-written → AI-generated transfer as domain shift, analogous to `MultiBanFakeDetect → BanFakeMM`.
- **MiRAGeNews: Multimodal Realistic AI-Generated News Detection** (2024) — https://arxiv.org/pdf/2410.09045
  Close public analogue for "sophisticated AI-generated adversarial attack" framing if `BanFakeMM`'s construction needs a citable methodology.

## Explainable AI / Forensics (Phase 6)

- **Grad-CAM** (Selvaraju et al., ICCV 2017) — https://arxiv.org/abs/1610.02391
  Foundational method behind `src/xai/gradcam_image.py`.
- **Pretrained Transformers for Multimodal Fake News Detection: Explainability using SHAP** (2025) — https://www.sciencedirect.com/science/article/abs/pii/S0952197625026211
  Closest direct precedent for Phase 6: SHAP applied to a BERT+ViT multimodal fake-news model.
- **Trust-Oriented Explainable AI for Fake News Detection** (2026) — https://arxiv.org/html/2603.11778
  Compares SHAP vs LIME vs Integrated Gradients including compute-cost tradeoffs, justifying the Partition-explainer choice in `src/xai/shap_text.py` under the Kaggle compute budget.

**Note on `BanFakeMM`**: a public dataset under this exact name could not be independently verified. If it is course-provided or team-collected, add its actual source link here once confirmed.

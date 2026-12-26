# CerebroSpheroid V6: System & Architectural Specification

**Status:** Active Native Architecture (`cerebro_v6`)  
**Lineage:** Forked cleanly from `cerebro_spheroid_v5` (lean fork, V6-native naming & defaults)

---

## 1. The Four Architectural Pillars of CerebroSpheroid V6

CerebroSpheroid V6 upgrades V5 with four orthogonal, mutually reinforcing innovations while preserving 100% unlocked concentric cortical shells (`0..K-1`), bare `bfloat16` remote checkpoints, and zero Google Drive dependency:

| Pillar | Module | Purpose |
| :--- | :--- | :--- |
| **1. Token-Free Dynamic Byte Chunking (H-Net DC)** | `src/byte_tokenizer.py`, `src/jax/hnet_chunking.py` | Replaces the 32k BPE embedding tax (`24.6M–32.8M` params) with a lossless 272-ID UTF-8 byte vocabulary (`0..255` raw bytes + `256..271` cognitive control tokens) and end-to-end learned causal segmentation (`3×–6×` compression) with TPU-static `lax.scan` patch pooling and symmetric de-chunking. |
| **2. Unified Causal Stream & Output-Only Deliberation** | `src/v6_config.py`, `src/jax/v6_model.py` | Encodes prompts and continuations in one unified causal KV stream (`is_causal=True`), eliminating the V5 `prompt_len=1 → 512` bidirectional-vs-causal transition cliff (`CE ≈ 23`). Multi-cycle deliberation runs strictly on model-generated output / `<think>` tokens. |
| **3. Elastic Latent Recurrence & `loop_draft`** | `src/jax/elastic_recurrence.py` | Injects a compact `256D` loop-budget conditioning vector `e_loop(i, C)` (cycle index `i`, total budget `C`, final-exit indicator) via zero-init low-rank per-shell adapters. Supports randomized budget training `C ~ {1,2,3,4}` and zero-extra-VRAM self-speculative decoding (`loop_draft_verify_jax`). |
| **4. Dual-Pathway Selective Book-Attention (`DP-SBA`)** | `src/jax/dp_sba.py` | Salience-gated ingestion (`s_t = sigmoid(w_s^T RMSNorm(h_t) + gamma * H_t + b_s)`) writes unmodified raw `(K, V)` into a static paged KV Book (`page_size = 32`) with compact Table-of-Contents (`toc_keys`) summaries. Pathway 2 queries TOC keys on demand, opens top-`m` pages verbatim, and runs exact full cross-attention. |

---

## 2. Native Byte Vocabulary (`vocab_size = 288`)

| ID Range | Meaning |
| :--- | :--- |
| `0..255` | Raw UTF-8 byte values (1:1 identity mapping, zero `<unk>`) |
| `256` | `<pad>` |
| `257` | `<s>` (BOS) |
| `258` | `</s>` (EOS) |
| `259` | `<|im_start|>` |
| `260` | `<|im_end|>` |
| `261` | `<think>` |
| `262` | `</think>` |
| `263` | `<tool_call>` |
| `264` | `</tool_call>` |
| `265` | `<tool_response>` |
| `266` | `</tool_response>` |
| `267` | `<kv_book>` |
| `268` | `</kv_book>` |
| `269` | `<context>` |
| `270` | `</context>` |
| `271` | `<image>` |
| `272` | `</image>` |
| `273` | `<audio>` |
| `274` | `</audio>` |
| `275` | `<video>` |
| `276` | `</video>` |
| `277` | `<|fim_prefix|>` |
| `278` | `<|fim_middle|>` |
| `279` | `<|fim_suffix|>` |
| `280..287` | Reserved control tokens (8 spare) |

---

## 3. Core Configuration Defaults (`ModelConfigV6`)

- `vocab_size = 288`
- `unified_causal_stream = True`
- `output_only_deliberation = True`
- `use_hnet_dc = True`, `dc_max_patch_len = 16`, `dc_target_ratio = 4.0`, `dc_ratio_loss_weight = 0.03`
- `use_loop_conditioning = True`, `loop_cond_dim = 256`, `loop_adapter_rank = 32`, `randomize_loop_budget = True`, `loop_budget_choices = (1, 2, 3, 4, 5, 6, 7, 8)`, `loop_budget_probs = (0.125,) * 8`
- `shell_swiglu_mult = 4` (empirical sweetspot on `N = 8,192` random facts, `C = 2`: `2×=0.824`, `3×=0.940`, **`4×=1.029`**, `6×=1.098`, `8×=1.127 b/p` vs. matched Transformer `0.731 b/p`; `4×` captures 91% of peak `8×` density)
- `use_dp_sba = True`, `sba_page_size = 32`, `sba_top_m_pages = 4`, `sba_local_window = 256`

---

## 4. 5-Dial Orthogonal Architecture & Staged Rollout Plan

CerebroSpheroid V6 treats five cognitive mechanisms as **orthogonal, composable dials** that stack in clean ablation stages (never enabled blindly all at once):

```text
[Incoming Token / Context]
   │
   ├─ (5) Verified Grounding (DP-SBA / Tools)   ── fetches exact facts when uncertain
   ├─ (4) Fast Weights (ΔW_fast)                ── remembers new session rules/facts
   ├─ (3) Latent Branching (M=2..4 hypotheses)  ── explores competing ideas in parallel
   ├─ (2) Pass Specialization                   ── Draft -> Verify -> Critique
   └─ (1) Dynamic Shell-Graph Routing           ── chooses which shells/tracts fire
```

| Rollout Stage | Mechanism(s) | Config Flag(s) | Status |
| :--- | :--- | :--- | :--- |
| **Stage 1** | Pass Specialization (`Draft -> Verify -> Critique`) + `DP-SBA` | `use_pass_specialization=True`, `use_dp_sba=True` | **Implemented & Active** |
| **Stage 2** | Dynamic Shell-Graph Routing (state-machine axonal tracts) | `use_shell_graph_routing=False` | Flag ready (ablate after Stage 1) |
| **Stage 3** | Latent Hypothesis Branching (`M=2..4` parallel branches) | `use_latent_branching=False`, `latent_branch_count=2` | Flag ready (ablate after Stage 2) |
| **Stage 4** | Fast Weights (`ΔW_fast` with strict norm/spectral clamp) | `use_fast_weights=False`, `fast_weight_rank=16`, `fast_weight_norm_cap=1.0` | Flag ready (ablate after Stage 3) |

---

## 5. 3-Head Pretraining Dataset Blend (`v6_three_head_pretrain`)

Config: `configs/v6_three_head_blend.json` | Scheduler: `src/v6_three_head_blend.py`

100% loss-bearing, zero-SFT contiguous pretraining blend keeping all three Pass Specialization heads (`draft=0`, `verify=1`, `critique=2`) at ≥15% share from Step 0 (with 20% cross-head loop-budget mixing for generalization):

| Stage | Progress | `draft` (`0`) | `verify` (`1`) | `critique` (`2`) | Primary Sources |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `stage_1_foundations` | 0%–40% | **55%** | **25%** | **20%** | FineWeb-Edu, FineWeb, Stack-Edu Python, Wikipedia, FineMath, peS2o, OWM, Cosmopedia v2 |
| `stage_2_grounding` | 40%–70% | **40%** | **35%** | **25%** | Elevated Wikipedia, FineMath, peS2o for exact DP-SBA recall |
| `stage_3_deep_reasoning` | 70%–90% | **30%** | **35%** | **35%** | Balanced 3-way mix; boosted Open-Web-Math proofs & Cosmopedia v2 |
| `stage_4_anneal` | 90%–100% | **25%** | **35%** | **40%** | Peak verification, math proofs, and high-score academic critique |

---

## 6. Trimodal Pretraining Blend (`v6_trimodal_pretrain`: Text + Vision + Audio)

Config: `configs/v6_trimodal_pretrain_blend.json` | Scheduler: `src/v6_trimodal_blend.py`

Trains all three modality heads (`text` byte-chunker, `image_stem`, `audio_stem`) simultaneously from Step 0 across 100% unlocked concentric shells using static TPU padding buckets:

| Stage | Progress | `text` | `vision` | `audio` | Primary Sources |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `stage_1_foundations` | 0%–35% | **65%** | **20%** | **15%** | FineWeb-Edu, Stack-Edu, Wikipedia, FineMath, Cosmopedia v2, PixMo-Cap, LLaVA-558K, LibriSpeech, Common Voice |
| `stage_2_grounding` | 35%–65% | **55%** | **25%** | **20%** | Elevated ShareGPT4V, SynthDoG OCR, AudioCaps, WavCaps |
| `stage_3_multimodal_reasoning` | 65%–85% | **50%** | **27%** | **23%** | Balanced multimodal reasoning & OCR/acoustic event understanding |
| `stage_4_anneal` | 85%–100% | **48%** | **28%** | **24%** | Sharp cross-modal alignment & exact verbatim recall |

**Static Bucket Contract:**
- `vision`: `[B, 3, 256, 256]` (buckets `224 / 256 / 384`, `16×16` patchify -> `196 / 256 / 576` tokens, normalized to `[-1, 1]`).
- `audio`: 16 kHz mono PCM `[B, 40960]` (`kernel_size=400`, `stride=160`, buckets `128 / 256 / 384` tokens, normalized to `[-1, 1]`).
- `text`: Byte-level IDs `[B, 2048]` (`ByteTokenizerV6`, buckets `512 / 1024 / 2048 / 4096`).

---

## 7. Entry Points & Control Token Notes

- **Canonical V6 pretraining entry point:** `training/train_v6_pretrain.py` (uses `ByteTokenizerV6`, `v6_full_forward_jax`, `v6_trimodal_blend.py`, `v6_three_head_blend.py`, random `C ∈ {1..8}`, bare `BF16` disk saves).
- **Legacy ported runner:** `training/train_v6_tpu_jax.py` is kept for historical V5→V6 migration reference (`training_rollout`).
- **Control token conventions:** `<pad>/<s>/</s>`, ChatML, `<think>`, `<tool_call>/<tool_response>`, `<image>/<audio>/<video>`, and FIM follow industry standards. `<kv_book>`/`</kv_book>` (`267`/`268`) are V6-specific; `<context>`/`</context>` (`269`/`270`) are conventionally literal XML in frontier models.
- **Checkpoint dtype note:** `save_jax_safetensors(..., bare_bf16=True)` writes strictly `BF16` weights on disk (zero `.opt.safetensors`), while `load_jax_checkpoint` promotes to `float32` in RAM by default.

---

## 8. Verification Protocol

Run the V6 GPU/JAX test suite after any architectural change:

```bash
/home/ajit/Documents/Startup/Active_Development/cerebro_spheroid_v5/.venv/bin/python -m pytest tests/test_v6_architecture.py -v
```

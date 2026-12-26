# Unified Causal Pretraining & Output-Only Deliberation Specification

**Status:** Proposed Architecture for Next Pretraining Run (V5.1 / V6)  
**Backward Compatibility:** Opt-in via `ModelConfigV5.unified_causal_stream: bool = False` (preserves 100% compatibility with existing V5 checkpoints).

---

## 1. Motivation: Why `prompt_len=1 → 512` Causes a Loss ≈ 23 Cliff

In the current V5 forward pass (`src/jax/v5_model.py::training_rollout`), pretraining splits input tokens across two asymmetric pathways:

1. **Prompt / Deliberation Pathway (`prompts`)**:
   - During base pretraining (`prompt_len=1`), `prompts` is always `[B, 1]` containing `<BOS>`.
   - Because `L == 1`, `encode_sensory` skips all 6 sensory self-attention layers (`run_self_attn = (L > 1)` is `False`).
   - `deliberate_cycles_jax` hits the `L_kv == 1` fast-path and bypasses `core.deliberation_probe` cross-attention.
   - As a result, `state` (`[B, K, D]`) collapses into a **single constant learned bias** added into every concentric shell at every target position `t = 0..T-1`.
2. **Teacher-Forced Target Pathway (`prev_tokens`)**:
   - All `2,048` / `4,096` document tokens enter via `prev_tokens` and pass through all 6 sensory self-attention layers with **`is_causal=True`**.

When transitioning to `midtrain_phase2` (`prompt_len=512`):
- **6-Layer Causal → Bidirectional Shock**: `encode_sensory(params, prompts, ...)` defaults to **`is_causal=False`**, suddenly feeding negative relative RoPE offsets (`k_pos > q_pos`) through 6 causally-trained Transformer layers.
- **Constant `state` Bias Shock**: `state` shifts abruptly from the constant `<BOS>` bias to a recency-pooled, bidirectionally-encoded 512-token deliberated vector, pushing all 16 concentric shells out of distribution at every target token and causing confident wrong logits (`CE ≈ 23`, >2× worse than random `ln(vocab) ≈ 10.4`).

---

## 2. Target Architecture

### Core Principles
1. **Prompt = Teacher-Forced Causal Context (Unified Stream)**:
   - Every token (context + continuation) is encoded by `encode_sensory(..., is_causal=True)` in a single causal distribution.
   - There is no bidirectional vs. causal split between prompt tokens and target tokens.
2. **Deliberation = Output-Only (`deliberate_cycles_jax` on Model Output)**:
   - Base pretraining does **not** broadcast a prompt-only `deliberate_cycles_jax` `state` bias over all target positions.
   - Multi-cycle concentric deliberation (`thinking_cycles > 1`) activates strictly on **model-generated output / `<think>` steps** during mid-training, SFT, GRPO, and autoregressive inference.
3. **100% Loss-Bearing Pretraining**:
   - Every token in the `4,096`-token window contributes to cross-entropy loss with zero wasted prompt slots.
4. **Exact `prompt_len` Invariance**:
   - Splitting a document at `prompt_len = 1`, `64`, `512`, or `2048` produces identical representations and loss on the continuation tokens (up to floating-point rounding).

---

## 3. Dataflow Across Training Stages

```text
[Stage 1: Base Pretraining — 100% Parallel Causal Teacher-Forcing]
  tokens[0..T-1]
    ──► encode_sensory(..., is_causal=True)  ──► flux[0..T-1], (K[0..T-1], V[0..T-1])
    ──► per-token concentric shells (K-1..0, 1 cycle, state_init = 0 or learned base)
    ──► causal Arcuate cross-resonance over (K[0..t], V[0..t])
    ──► motor readout ──► CE loss on ALL T tokens (predicting tokens[1..T])

[Stage 2: Mid-Training / SFT / GRPO / Inference — Causal Prefill + Output-Only Deliberation]
  prompt[0..P-1]
    ──► encode_sensory(..., is_causal=True)  ──► cached (K_prompt, V_prompt)  [KV-cache reusable across turns]
  output / <think> step t (model-generated tokens)
    ──► encode_sensory(prev_generated_tok, is_causal=True, pos_offset=P+t)
    ──► deliberate_cycles_jax(thinking_cycles=2..4, sensory_kv=(K_all, V_all))
    ──► Arcuate cross-resonance ──► motor readout ──► next token
```

---

## 4. Planned Implementation Changes

### 4.1 `src/v5_config.py`
Add two explicit architectural flags to `ModelConfigV5` (defaulting to `False` for V5 checkpoint compatibility):
- `unified_causal_stream: bool = False` — Forces `is_causal=True` for text prompts in `encode_sensory` and uses a single unified causal KV stream during parallel teacher-forcing.
- `output_only_deliberation: bool = False` — Disables broadcast prompt-level `deliberate_cycles_jax` during parallel pretraining; runs `deliberate_cycles_jax` strictly on model-generated output / `<think>` tokens during autoregressive rollouts, SFT/GRPO, and inference.

### 4.2 `src/jax/v5_model.py`
1. **Causal Prompt Encoding**:
   - When `config.unified_causal_stream` is `True`, pass `is_causal=True` to `encode_sensory` for text `prompts` (both in `training_rollout` and `generate_causal_prefill_jax`).
   - Multimodal stems (`images`, `audio`) remain bidirectional over their own perceptual prefix tokens if present, while text tokens remain strictly causal.
2. **Unified Teacher-Forced Forward Pass**:
   - Concatenate `prompts` and `prev_tokens` into a single contiguous sequence `[B, P + T - 1]` for one `encode_sensory(..., is_causal=True)` call (eliminating the dead `-100` silence slot and `left_pad_causal_dpa` tail-padding overhead).
   - Remove the constant `<BOS>` `prompt_flux` broadcast when `config.output_only_deliberation` is `True` (initialize concentric shell input per token directly from `rad_prof * tf_flux[t]`).
3. **Output-Only Deliberation**:
   - In `_emit_gen` / autoregressive rollout (and optionally SFT/GRPO output spans), run `deliberate_cycles_jax` on the model's evolving latent state conditioned on the causal KV cache `(K_prompt || K_generated, V_prompt || V_generated)`.

### 4.3 `training/train_v5_tpu_jax.py` & `src/rectified_streamer.py`
- Base pretraining remains 100% loss-bearing contiguous documents (`total_window = 2048` / `4096`) with zero prompt-slot waste.
- No `midtrain_phase2` prompt-split workaround is needed to "wake up" bidirectional prompt weights.
- SFT / GRPO / scheduled-sampling rollouts enable `thinking_cycles=2..4` on assistant output / `<think>` tokens.

---

## 5. Verification Plan (Before Launching Next Pretraining Run)

1. **`prompt_len` Invariance Test**:
   - Given a fixed 1,024-token sequence, verify that `training_rollout` with `(prompt_len=1, target_len=1023)` and `(prompt_len=512, target_len=512)` produce matching logits and per-token CE loss on the final 512 tokens (`atol < 1e-2` in `bf16`).
2. **Train-vs-Inference Parity Test**:
   - Verify teacher-forced logits match step-by-step `generate_causal_prefill_jax` logits on the same prefix + continuation.
3. **Standard Suite**:
   - Run the full repository verification suite (`test_autonomous_smollm2_curriculum.py`, `test_act_tool_calling_boundary.py`, `test_stage_transitions_and_chunking.py`, `test_graded_curriculum.py`, `test_jax_scmer.py`).

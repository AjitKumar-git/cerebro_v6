"""
CerebroSpheroid V6 Comprehensive Architecture Verification Suite
================================================================

Tests all four V6 pillars end-to-end in JAX:
1. Token-free UTF-8 ByteTokenizerV6 (lossless round-trip, cognitive tokens, 272 vocab)
2. H-Net Dynamic Byte Chunking (causal invariance, static shapes, ratio loss, gradients)
3. Elastic Latent Recurrence (e_loop(i, C), budget sampling, loop_draft exact verification)
4. Dual-Pathway Selective Book-Attention (salience gating, paged KV Book, TOC needle retrieval)
5. Integrated ModelConfigV6 + init_params_v6 (parameter savings vs 32k BPE, V6 param groups,
   unified_causal_stream causal prompt encoding)
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from src.byte_tokenizer import (
    AUDIO_END_ID,
    AUDIO_ID,
    BOS_ID,
    CONTEXT_END_ID,
    CONTEXT_ID,
    EOS_ID,
    FIM_MIDDLE_ID,
    FIM_PREFIX_ID,
    FIM_SUFFIX_ID,
    IMAGE_END_ID,
    IMAGE_ID,
    KV_BOOK_END_ID,
    KV_BOOK_ID,
    PAD_ID,
    THINK_END_ID,
    THINK_ID,
    TOOL_CALL_END_ID,
    TOOL_CALL_ID,
    TOOL_RESP_END_ID,
    TOOL_RESP_ID,
    TOTAL_VOCAB_SIZE,
    VIDEO_END_ID,
    VIDEO_ID,
    ByteTokenizerV6,
)
from src.v6_config import ModelConfigV6, infer_v6_config_from_state_dict
from src.jax.hnet_chunking import (
    compute_boundary_probs_jax,
    dechunk_to_bytes_jax,
    encode_bytes_to_chunks_jax,
    init_hnet_dc_params,
)
from src.jax.elastic_recurrence import (
    extract_loop_metadata,
    init_loop_conditioning_params,
    loop_conditioning_embedding,
    loop_draft_verify_jax,
    loop_shell_modulation,
    resolve_pass_role_id,
    sample_loop_budget,
)
from src.jax.dp_sba import (
    build_paged_kv_book_jax,
    compute_salience_scores_jax,
    init_dp_sba_params,
    open_book_verify_jax,
)
from src.jax.v6_model import deliberate_cycles_jax, encode_sensory, init_params_v6


def test_byte_tokenizer_roundtrip_and_special_tokens():
    tok = ByteTokenizerV6()
    assert tok.vocab_size == TOTAL_VOCAB_SIZE == 288

    sample = (
        "<|im_start|>user\n"
        "<image>img</image><audio>wav</audio><video>clip</video>"
        "<|fim_prefix|>def f():<|fim_suffix|>return x<|fim_middle|>x=1"
        "Compute 17 × 23 + π ≈ ? 日本語 🚀\n"
        "```python\nprint('ok')\n```<|im_end|>\n"
        "<|im_start|>assistant\n"
        "<context>Ref doc: pH=7.4</context>"
        "<kv_book>page=2 key=needle</kv_book>"
        "<think>17*23=391</think>"
        "<tool_call>CALCULATOR: 391 + 3.14159</tool_call>"
        "<tool_response>394.14159</tool_response>"
        "Answer: 394.14159<|im_end|>"
    )
    ids = tok.encode(sample, add_bos=True, add_eos=True)
    assert ids[0] == BOS_ID
    assert ids[-1] == EOS_ID
    assert CONTEXT_ID in ids and CONTEXT_END_ID in ids
    assert KV_BOOK_ID in ids and KV_BOOK_END_ID in ids
    assert IMAGE_ID in ids and IMAGE_END_ID in ids
    assert AUDIO_ID in ids and AUDIO_END_ID in ids
    assert VIDEO_ID in ids and VIDEO_END_ID in ids
    assert FIM_PREFIX_ID in ids and FIM_MIDDLE_ID in ids and FIM_SUFFIX_ID in ids
    assert THINK_ID in ids and THINK_END_ID in ids
    assert TOOL_CALL_ID in ids and TOOL_CALL_END_ID in ids
    assert TOOL_RESP_ID in ids and TOOL_RESP_END_ID in ids

    cfg = ModelConfigV6()
    assert cfg.vocab_size == 288
    assert cfg.kv_book_token_id == KV_BOOK_ID == 267
    assert cfg.kv_book_end_token_id == KV_BOOK_END_ID == 268
    assert cfg.context_token_id == CONTEXT_ID == 269
    assert cfg.context_end_token_id == CONTEXT_END_ID == 270
    assert cfg.image_token_id == IMAGE_ID == 271
    assert cfg.audio_token_id == AUDIO_ID == 273
    assert cfg.video_token_id == VIDEO_ID == 275
    assert cfg.fim_prefix_token_id == FIM_PREFIX_ID == 277

    decoded = tok.decode(ids, skip_special_tokens=False)
    assert decoded == f"<s>{sample}</s>"

    batch = tok.encode_batch(["hi", "hello world"], max_len=16)
    assert len(batch) == 2 and all(len(b) == 16 for b in batch)
    assert batch[0][-1] == PAD_ID


def test_hnet_dc_causal_invariance_static_shapes_and_grads():
    key = jax.random.PRNGKey(0)
    k_p, k_x = jax.random.split(key)
    bsz, seq_len, dim, max_chunks = 2, 48, 64, 24

    params = init_hnet_dc_params(k_p, dim=dim)
    x = jax.random.normal(k_x, (bsz, seq_len, dim))
    valid_mask = jnp.ones((bsz, seq_len), dtype=jnp.float32)

    # Causal invariance: mutating future bytes must NOT affect past boundary probs
    x_future_changed = x.at[:, 24:, :].set(x[:, 24:, :] + 10.0)
    p1, _ = compute_boundary_probs_jax(params, x, valid_mask=valid_mask, max_patch_len=8)
    p2, _ = compute_boundary_probs_jax(params, x_future_changed, valid_mask=valid_mask, max_patch_len=8)
    assert jnp.allclose(p1[:, :24], p2[:, :24], atol=1e-5)

    # End-to-end encode -> dechunk + gradient flow
    def loss_fn(p):
        chunks, cmask, cids, bprobs, _bste, aux = encode_bytes_to_chunks_jax(
            p, x, valid_mask=valid_mask, max_chunks=max_chunks, max_patch_len=8, target_ratio=4.0
        )
        assert chunks.shape == (bsz, max_chunks, dim)
        assert cmask.shape == (bsz, max_chunks)
        assert cids.shape == (bsz, seq_len)
        recon = dechunk_to_bytes_jax(p, chunks, cids, x, bprobs)
        assert recon.shape == (bsz, seq_len, dim)
        return jnp.mean(jnp.square(recon - x)) + 0.05 * aux["dc_ratio_loss"]

    loss_val, grads = jax.value_and_grad(loss_fn)(params)
    assert jnp.isfinite(loss_val)
    # Verify key DC projections receive non-zero gradients
    assert float(jnp.linalg.norm(grads["dc.down_proj.weight"])) > 0.0
    assert float(jnp.linalg.norm(grads["dc.up_proj.weight"])) > 0.0
    assert float(jnp.linalg.norm(grads["dc.q_proj.weight"])) > 0.0
    assert float(jnp.linalg.norm(grads["dc.boundary_bias"])) > 0.0


def test_elastic_recurrence_conditioning_and_loop_draft():
    key = jax.random.PRNGKey(42)
    params = init_loop_conditioning_params(key, num_shells=8, surface_dim=64, max_loop_budget=8, loop_cond_dim=128)

    e_0_2 = loop_conditioning_embedding(params, 0, 2)
    e_1_2 = loop_conditioning_embedding(params, 1, 2)
    e_1_4 = loop_conditioning_embedding(params, 1, 4)
    assert e_0_2.shape == (128,)
    assert not jnp.allclose(e_0_2, e_1_2)
    assert not jnp.allclose(e_1_2, e_1_4)

    # Stage 1 Pass Specialization: Draft (0) -> Verify (1) -> Critique (2)
    assert int(resolve_pass_role_id(0, 3)) == 0  # DRAFT
    assert int(resolve_pass_role_id(1, 3)) == 1  # VERIFY
    assert int(resolve_pass_role_id(2, 3)) == 2  # CRITIQUE
    assert int(resolve_pass_role_id(1, 2)) == 1  # VERIFY on 2-cycle exit

    # Tiny near-zero up adapter (1e-3) -> negligible shock at init with live Step-0 grads!
    delta0 = loop_shell_modulation(params, 0, 2)
    assert delta0.shape == (8, 64)
    assert float(jnp.max(jnp.abs(delta0))) < 1e-2

    # Sample loop budgets uniformly across all 8 cycles {1..8}
    keys = jax.random.split(key, 512)
    samples = jax.vmap(lambda k: sample_loop_budget(k))(keys)
    assert bool(jnp.all((samples >= 1) & (samples <= 8)))
    assert len(set(int(x) for x in np.array(samples))) == 8

    # loop_draft greedy verification: first 2 match, 3rd mismatches -> accept 2, fallback to verify[2]
    draft_logits = jnp.zeros((1, 4, 16))
    verify_logits = jnp.zeros((1, 4, 16)).at[0, 0, 3].set(10.0).at[0, 1, 7].set(10.0).at[0, 2, 11].set(10.0).at[0, 3, 5].set(10.0)
    draft_tokens = jnp.array([[3, 7, 9, 5]], dtype=jnp.int32)
    acc_mask, n_acc, fb = loop_draft_verify_jax(draft_logits, verify_logits, draft_tokens, temperature=0.0)
    assert np.array_equal(np.array(acc_mask[0]), np.array([True, True, False, False]))
    assert int(n_acc[0]) == 2
    assert int(fb[0]) == 11

    meta = extract_loop_metadata(ModelConfigV6())
    assert meta["use_loop_conditioning"] is True
    assert meta["loop_cond_dim"] == 256


def test_dp_sba_salience_and_exact_needle_page_retrieval():
    key = jax.random.PRNGKey(7)
    k_p, k_kv, k_q = jax.random.split(key, 3)
    bsz, num_heads, seq_len, head_dim = 1, 4, 256, 16
    surface_dim = num_heads * head_dim  # 64
    page_size = 32  # 8 pages total

    params = init_dp_sba_params(k_p, surface_dim=surface_dim, num_heads=num_heads)
    # Plant a distinct needle vector inside page 2 (tokens 64..95)
    k_raw = jax.random.normal(k_kv, (bsz, num_heads, seq_len, head_dim)) * 0.1
    v_raw = jax.random.normal(k_q, (bsz, num_heads, seq_len, head_dim)) * 0.1
    needle = jnp.ones((head_dim,), dtype=jnp.float32) * 5.0
    k_raw = k_raw.at[:, :, 70, :].set(needle)
    v_raw = v_raw.at[:, :, 70, :].set(needle)

    # Make entropy high at the needle position to verify salience gating
    h_dummy = jnp.zeros((bsz, seq_len, surface_dim))
    entropy = jnp.zeros((bsz, seq_len)).at[:, 70].set(8.0)
    salience = compute_salience_scores_jax(params, h_dummy, entropy=entropy)
    assert float(salience[0, 70]) > float(salience[0, 10]) + 0.5

    book = build_paged_kv_book_jax(params, k_raw, v_raw, salience, page_size=page_size)
    assert book["k_pages"].shape == (bsz, 8, page_size, num_heads, head_dim)
    assert book["toc_keys"].shape == (bsz, 8, num_heads, head_dim)

    # Query aligned with needle (use identity q_proj for deterministic TOC verification)
    params_id = dict(params)
    params_id["sba.q_proj.weight"] = jnp.eye(surface_dim)
    params_id["sba.verify_gate"] = jnp.array(10.0)
    query_state = jnp.tile(needle, (num_heads,))[None, None, :]  # [1, 1, 64]
    delta, top_idx = open_book_verify_jax(params_id, query_state, book, top_m_pages=2, num_heads=num_heads)
    assert delta.shape == (bsz, 1, surface_dim)
    assert 2 in [int(x) for x in top_idx[0, 0]], f"Expected needle page 2 in top pages, got {top_idx[0, 0]}"


def test_v6_model_init_params_and_unified_causal_stream():
    cfg = ModelConfigV6(
        vocab_size=272,
        surface_dim=128,
        radial_dim=64,
        num_shells=4,
        num_shortcut_tracts=8,
        top_k_tracts=4,
        num_heads=4,
        num_sensory_layers=2,
        max_phase_steps=128,
        sensory_position_steps=128,
        thinking_cycles=2,
        use_engram=False,
    )
    key = jax.random.PRNGKey(123)
    params, _buffers = init_params_v6(key, cfg)

    # All 3 new V6 param groups initialized cleanly
    assert any(k.startswith("dc.") for k in params)
    assert any(k.startswith("loop.") for k in params)
    assert any(k.startswith("sba.") for k in params)

    # Auto-detection from state_dict keys works accurately
    inferred = infer_v6_config_from_state_dict(params)
    assert inferred.use_hnet_dc is True
    assert inferred.use_loop_conditioning is True
    assert inferred.use_dp_sba is True

    # Embedding table parameter savings: 272 * 128 = 34,816 vs 32,000 * 128 = 4,096,000 (>99% reduction!)
    emb_key = [k for k in params if "embed" in k and params[k].ndim == 2 and params[k].shape[0] == 272]
    assert len(emb_key) >= 1, f"Expected 272-row byte embedding matrix, keys={[k for k in params if 'embed' in k]}"

    # Unified causal stream: prompt token t cannot see future prompt tokens > t
    prompt = jnp.array([[BOS_ID, 72, 101, 108, 108, 111, 32, 86, 54]], dtype=jnp.int32)
    prompt_future = prompt.at[:, 5:].set(jnp.array([[88, 89, 90, 91]], dtype=jnp.int32))
    f1, _ = encode_sensory(params, prompt, config=cfg, is_causal=True)
    f2, _ = encode_sensory(params, prompt_future, config=cfg, is_causal=True)
    assert jnp.allclose(f1[:, :5, :], f2[:, :5, :], atol=1e-4)


def test_deliberate_cycles_wires_loop_and_sba_with_grads():
    cfg = ModelConfigV6(
        vocab_size=288,
        surface_dim=128,
        radial_dim=64,
        num_shells=4,
        num_shortcut_tracts=8,
        top_k_tracts=4,
        num_heads=4,
        num_sensory_layers=2,
        max_phase_steps=128,
        sensory_position_steps=128,
        thinking_cycles=8,
        sba_page_size=16,
        sba_top_m_pages=2,
        use_engram=False,
    )
    key = jax.random.PRNGKey(999)
    params, buffers = init_params_v6(key, cfg)
    prompt = jax.random.randint(key, (2, 48), 0, 256, dtype=jnp.int32)
    # Give DP-SBA verify_gate a small non-zero value so upstream sba.* grads also flow cleanly
    params["sba.verify_gate"] = jnp.array(-2.0, dtype=jnp.float32)

    def loss_fn(p):
        flux, kv = encode_sensory(p, prompt, config=cfg, is_causal=True)
        init_state = jnp.broadcast_to(flux[:, -1:, :], (2, cfg.num_shells, cfg.surface_dim))
        final_state, _ponder = deliberate_cycles_jax(
            p,
            init_state,
            buffers,
            config=cfg,
            is_training=True,
            sensory_kv=kv,
            total_cycles_override=3,  # exercises DRAFT(0) -> VERIFY(1) -> CRITIQUE(2)
        )
        return jnp.mean(jnp.square(final_state))

    loss_val, grads = jax.value_and_grad(loss_fn)(params)
    assert jnp.isfinite(loss_val)
    # loop.shell_up receives non-zero gradients on every single shell (0..K-1)
    assert float(jnp.linalg.norm(grads["loop.shell_up"])) > 0.0
    for k in range(cfg.num_shells):
        assert float(jnp.linalg.norm(grads["loop.shell_up"][k])) > 0.0
        assert float(jnp.linalg.norm(grads["core.intra_swiglu.w_down"][k])) > 0.0
    # sba.verify_gate participates in backprop
    assert float(jnp.abs(grads["sba.verify_gate"])) > 0.0

    # Verify smooth execution across C=1, C=3, and C=8
    flux, kv = encode_sensory(params, prompt, config=cfg, is_causal=True)
    init_state = jnp.broadcast_to(flux[:, -1:, :], (2, cfg.num_shells, cfg.surface_dim))
    for c_budget in (1, 3, 8):
        out_s, _ = deliberate_cycles_jax(
            params,
            init_state,
            buffers,
            config=cfg,
            is_training=False,
            sensory_kv=kv,
            total_cycles_override=c_budget,
        )
        assert out_s.shape == (2, cfg.num_shells, cfg.surface_dim)
        assert jnp.all(jnp.isfinite(out_s))

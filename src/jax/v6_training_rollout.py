"""
CerebroSpheroid V6: Training Rollout Module (`src/jax/v6_training_rollout.py`)
=============================================================================

Extracted verbatim from `src/jax/v6_model.py` for modularity.
Backward-compatible re-export remains available via `src.jax.v6_model.training_rollout`.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

try:
    from ..v6_config import ModelConfigV6
except ImportError:
    from src.v6_config import ModelConfigV6

try:
    from .v6_model import (
        _apply_fast_exit_axon,
        _apply_shortcut_tract_dropout,
        _apply_shortcut_tracts,
        _cap_shortcut_conductances,
        _chunked_mha_jax,
        _compute_calibrated_thinking_confidence_loss,
        _compute_fast_exit_gate,
        _compute_mot_balance_loss,
        _compute_radial_profile_jax,
        _compute_shell_balance_loss,
        _compute_token_ce_and_z_loss,
        _contract_shortcut_tracts,
        _effective_shell_gains,
        _effective_shortcut_gate,
        _effective_shortcut_mix_scale,
        _effective_sync_inward_alphas,
        _encode_sensory_cached_step,
        _extract_surface_readout_jax,
        _per_token_delib_cycles_jax,
        _prepare_sensory_memory_prefix_jax,
        _project_shell_pool,
        _route_dynamic_mot_simplex,
        apply_rope,
        deliberate_cycles_jax,
        emit_step,
        encode_audio_stem,
        encode_image_stem,
        encode_sensory,
        project_perceptual,
        rms_norm,
        swiglu,
        transform_spectral_core_jax,
        constrain_sharding,
        get_mesh_axis_sizes,
        init_engram_context_jax,
        roll_engram_context_jax,
    )
except ImportError:
    from src.jax.v6_model import (
        _apply_fast_exit_axon,
        _apply_shortcut_tract_dropout,
        _apply_shortcut_tracts,
        _cap_shortcut_conductances,
        _chunked_mha_jax,
        _compute_calibrated_thinking_confidence_loss,
        _compute_fast_exit_gate,
        _compute_mot_balance_loss,
        _compute_radial_profile_jax,
        _compute_shell_balance_loss,
        _compute_token_ce_and_z_loss,
        _contract_shortcut_tracts,
        _effective_shell_gains,
        _effective_shortcut_gate,
        _effective_shortcut_mix_scale,
        _effective_sync_inward_alphas,
        _encode_sensory_cached_step,
        _extract_surface_readout_jax,
        _per_token_delib_cycles_jax,
        _prepare_sensory_memory_prefix_jax,
        _project_shell_pool,
        _route_dynamic_mot_simplex,
        apply_rope,
        deliberate_cycles_jax,
        emit_step,
        encode_audio_stem,
        encode_image_stem,
        encode_sensory,
        project_perceptual,
        rms_norm,
        swiglu,
        transform_spectral_core_jax,
        constrain_sharding,
        get_mesh_axis_sizes,
        init_engram_context_jax,
        roll_engram_context_jax,
    )


def training_rollout(
    params: Dict[str, jnp.ndarray],
    prompts: jnp.ndarray,
    target_len: int,
    buffers: Tuple[jnp.ndarray, jnp.ndarray],
    config: Optional[ModelConfigV6] = None,
    feedback_tokens: Optional[jnp.ndarray] = None,
    sampling_p: float = 1.0,
    pitfall_prob: float = 0.0,
    pad_id: int = 0,
    repetition_penalty: float = 1.25,
    targets: Optional[jnp.ndarray] = None,
    remat: bool = False,
    persona_id: Optional[int] = None,
    feedback_is_shifted: bool = True,
    pure_teacher_forcing: Optional[bool] = None,
    seed_token_id: Optional[int] = None,
    deliberation_mode: str = "scheduled",
    interleave_stride: int = 2,
    predictive_gain: float = 0.5,
    images: Optional[jnp.ndarray] = None,
    audio: Optional[jnp.ndarray] = None,
    perceptual_inputs: Optional[jnp.ndarray] = None,
    anchor_token_id: int = 3191,
    anchor_weight: float = 3.5,
    use_anchor_loss: bool = True,
    encephalization_alpha: float = 1.0,
    target_weights: Optional[jnp.ndarray] = None,
    temperature: Optional[float] = None,
    key: Optional[jax.Array] = None,
    return_tokens: bool = False,
    mesh: Optional[Any] = None,
    memory_ids: Optional[jnp.ndarray] = None,
    memory_kv: Optional[Tuple[jnp.ndarray, jnp.ndarray]] = None,
    memory_valid_mask: Optional[jnp.ndarray] = None,
    memory_keys_pre_rotated: bool = False,
    prefill_tokens: Optional[jnp.ndarray] = None,
    prefill_len: Optional[Union[int, jnp.ndarray]] = None,
    shortcut_dropout_key: Optional[jax.Array] = None,
) -> Union[jnp.ndarray, Tuple[jnp.ndarray, jnp.ndarray]]:
    """Differentiable training and autoregressive generation rollout in pure JAX."""
    # Dual-Pass Twin Resonance: runs teacher-forcing pass and deliberative rollout pass on identical tokens
    if deliberation_mode == "dual_pass" and targets is not None:
        loss_tf = training_rollout(
            params=params,
            prompts=prompts,
            target_len=target_len,
            buffers=buffers,
            config=config,
            feedback_tokens=feedback_tokens,
            sampling_p=1.0,
            pitfall_prob=0.0,
            pad_id=pad_id,
            repetition_penalty=repetition_penalty,
            targets=targets,
            remat=remat,
            persona_id=persona_id,
            feedback_is_shifted=feedback_is_shifted,
            pure_teacher_forcing=True,
            deliberation_mode="teacher_forcing",
            images=images,
            audio=audio,
            perceptual_inputs=perceptual_inputs,
            seed_token_id=seed_token_id,
            interleave_stride=interleave_stride,
            predictive_gain=predictive_gain,
            anchor_token_id=anchor_token_id,
            anchor_weight=anchor_weight,
            use_anchor_loss=use_anchor_loss,
            encephalization_alpha=encephalization_alpha,
            target_weights=target_weights,
            temperature=temperature,
            key=key,
            mesh=mesh,
            memory_ids=memory_ids,
            memory_kv=memory_kv,
            memory_valid_mask=memory_valid_mask,
            memory_keys_pre_rotated=memory_keys_pre_rotated,
            shortcut_dropout_key=(jax.random.fold_in(shortcut_dropout_key, 10) if shortcut_dropout_key is not None else None),
        )
        loss_delib = training_rollout(
            params=params,
            prompts=prompts,
            target_len=target_len,
            buffers=buffers,
            config=config,
            feedback_tokens=feedback_tokens,
            sampling_p=sampling_p,
            pitfall_prob=pitfall_prob,
            pad_id=pad_id,
            repetition_penalty=repetition_penalty,
            targets=targets,
            remat=remat,
            persona_id=persona_id,
            feedback_is_shifted=feedback_is_shifted,
            pure_teacher_forcing=False,
            deliberation_mode="scheduled",
            seed_token_id=seed_token_id,
            interleave_stride=interleave_stride,
            predictive_gain=predictive_gain,
            images=images,
            audio=audio,
            perceptual_inputs=perceptual_inputs,
            anchor_token_id=anchor_token_id,
            anchor_weight=anchor_weight,
            use_anchor_loss=use_anchor_loss,
            encephalization_alpha=encephalization_alpha,
            target_weights=target_weights,
            temperature=temperature,
            key=key,
            mesh=mesh,
            memory_ids=memory_ids,
            memory_kv=memory_kv,
            memory_valid_mask=memory_valid_mask,
            memory_keys_pre_rotated=memory_keys_pre_rotated,
            shortcut_dropout_key=(jax.random.fold_in(shortcut_dropout_key, 11) if shortcut_dropout_key is not None else None),
        )
        return 0.5 * loss_tf + 0.5 * loss_delib

    target_dtype = params["sensory.embedding.weight"].dtype
    _remat_mode = str(remat).lower() if isinstance(remat, str) else ("true" if remat else "false")
    _is_selective_remat = (_remat_mode == "selective") and (targets is not None)
    use_remat = bool(remat) and (_remat_mode != "false") and (targets is not None)
    use_sensory_remat = use_remat and (not _is_selective_remat)

    # 0. Optional Pillar 2 sensory_kv Memory Prefix (positions 0 .. L_mem - 1)
    mem_kv, mem_valid_mask, L_mem = _prepare_sensory_memory_prefix_jax(
        params=params,
        batch_size=int(prompts.shape[0]),
        config=config,
        pad_id=pad_id,
        memory_ids=memory_ids,
        memory_kv=memory_kv,
        memory_valid_mask=memory_valid_mask,
        use_remat=use_sensory_remat,
        mesh=mesh,
    )

    # 1. Sensory Ingestion (Multimodal Images, Audio, Perceptual Flux or Text)
    sensory_tokens_list = []
    if images is not None and "image_stem.conv.weight" in params:
        p_size = getattr(config, "image_patch_size", 16) if config is not None else 16
        sensory_tokens_list.append(encode_image_stem(params, images, patch_size=p_size))
    if audio is not None and "audio_stem.conv.weight" in params:
        sensory_tokens_list.append(encode_audio_stem(params, audio))
    if perceptual_inputs is not None:
        sensory_tokens_list.append(perceptual_inputs)

    has_perceptual = len(sensory_tokens_list) > 0 and "perceptual.linear.weight" in params
    if has_perceptual:
        raw_p_flux = jnp.concatenate(sensory_tokens_list, axis=1)  # [B, P_total, v_dim]
        B_vis, P_vis, _ = raw_p_flux.shape
        vis_flux = project_perceptual(params, raw_p_flux)  # [B, P_total, surface_dim]
        w_emb = params["sensory.embedding.weight"]
        if prompts.ndim == 2 and prompts.dtype in (jnp.int32, jnp.int64):
            txt_emb = w_emb[prompts]
            combined_emb = jnp.concatenate([vis_flux, txt_emb], axis=1)
            sensory_flux, sensory_kv = encode_sensory(params, combined_emb, config=config, pos_offset=L_mem, use_remat=use_sensory_remat, mesh=mesh)
            vis_mask = jnp.ones((B_vis, P_vis), dtype=jnp.float32)
            txt_mask = (prompts != pad_id).astype(jnp.float32)
            combined_mask = jnp.concatenate([vis_mask, txt_mask], axis=1)
            total_prompt_L = L_mem + P_vis + prompts.shape[1]
            pos_idx = jnp.arange(P_vis + prompts.shape[1], dtype=jnp.float32)[None, :]
            last_valid_pos = jnp.max(jnp.where(combined_mask > 0.0, pos_idx, 0.0), axis=1, keepdims=True)
            recency_weights = jnp.exp(0.05 * (pos_idx - last_valid_pos)) * combined_mask
            weight_sum = jnp.maximum(jnp.sum(recency_weights, axis=1, keepdims=True), 1.0)
            prompt_flux = (
                jnp.sum(sensory_flux.astype(jnp.float32) * recency_weights[:, :, None], axis=1) / weight_sum
            ).astype(target_dtype)
            prompt_valid = (combined_mask > 0.0)[:, None, None, :]
            has_valid_p = jnp.any(combined_mask > 0.0, axis=1)
            resp_pos_offset = L_mem + jnp.where(has_valid_p, last_valid_pos[:, 0].astype(jnp.int32) + 1, 0)
        else:
            combined_emb = jnp.concatenate([vis_flux, prompts], axis=1)
            sensory_flux, sensory_kv = encode_sensory(params, combined_emb, config=config, pos_offset=L_mem, use_remat=use_sensory_remat, mesh=mesh)
            comb_L = combined_emb.shape[1]
            total_prompt_L = L_mem + comb_L
            pos_idx = jnp.arange(comb_L, dtype=jnp.float32)[None, :]
            recency_weights = jnp.exp(0.05 * (pos_idx - float(max(comb_L - 1, 0))))
            weight_sum = jnp.maximum(jnp.sum(recency_weights, axis=1, keepdims=True), 1.0)
            prompt_flux = (
                jnp.sum(sensory_flux.astype(jnp.float32) * recency_weights[:, :, None], axis=1) / weight_sum
            ).astype(target_dtype)
            prompt_valid = jnp.ones((B_vis, 1, 1, comb_L), dtype=bool)
            resp_pos_offset = total_prompt_L
        B = B_vis
    else:
        B, L = prompts.shape
        total_prompt_L = L_mem + L
        prompt_valid = (prompts != pad_id)[:, None, None, :]
        _unified_causal = bool(config is not None and getattr(config, "unified_causal_stream", False))
        sensory_flux, sensory_kv = encode_sensory(
            params,
            prompts,
            config=config,
            pos_offset=L_mem,
            attn_mask=prompt_valid,
            is_causal=_unified_causal,
            use_remat=use_sensory_remat,
            mesh=mesh,
        )
        mask_2d = (prompts != pad_id).astype(jnp.float32)  # [B, L]
        pos_idx = jnp.arange(L, dtype=jnp.float32)[None, :]  # [1, L]
        last_valid_pos = jnp.max(jnp.where(mask_2d > 0.0, pos_idx, 0.0), axis=1, keepdims=True)
        recency_weights = jnp.exp(0.05 * (pos_idx - last_valid_pos)) * mask_2d
        weight_sum = jnp.maximum(jnp.sum(recency_weights, axis=1, keepdims=True), 1.0)
        prompt_flux = (
            jnp.sum(sensory_flux.astype(jnp.float32) * recency_weights[:, :, None], axis=1) / weight_sum
        ).astype(target_dtype)
        # Per-sample response position offset equals L_mem + actual non-pad prompt length
        has_valid_p = jnp.any(mask_2d > 0.0, axis=1)
        resp_pos_offset = L_mem + jnp.where(has_valid_p, last_valid_pos[:, 0].astype(jnp.int32) + 1, 0)

    use_rope_rollout = bool(config is not None and getattr(config, "use_rope", True))
    rope_theta_rollout = config.rope_theta if config is not None else 500000.0
    delib_keys_pre_rotated = False
    if mem_kv is not None and L_mem > 0:
        if memory_keys_pre_rotated and use_rope_rollout:
            p_only_len = sensory_kv[0].shape[2]
            p_k_rot = apply_rope(
                sensory_kv[0],
                jnp.arange(p_only_len, dtype=jnp.int32) + L_mem,
                theta=rope_theta_rollout,
            )
            sensory_kv = (
                jnp.concatenate([mem_kv[0].astype(p_k_rot.dtype), p_k_rot], axis=2),
                jnp.concatenate([mem_kv[1].astype(sensory_kv[1].dtype), sensory_kv[1]], axis=2),
            )
            delib_keys_pre_rotated = True
        else:
            sensory_kv = (
                jnp.concatenate([mem_kv[0].astype(sensory_kv[0].dtype), sensory_kv[0]], axis=2),
                jnp.concatenate([mem_kv[1].astype(sensory_kv[1].dtype), sensory_kv[1]], axis=2),
            )
        prompt_valid = jnp.concatenate([mem_valid_mask, prompt_valid], axis=-1)

    num_shells = config.num_shells if config is not None else 32
    surface_dim = config.surface_dim if config is not None else 768
    vocab_size = config.vocab_size if config is not None else 32000
    thinking_cycles = config.thinking_cycles if config is not None else 4

    # Initial concentric state with radial laminar depth profile ensuring all shells receive signal
    radial_profile = _compute_radial_profile_jax(num_shells, config=config, dtype=jnp.float32)
    state = (jnp.broadcast_to(prompt_flux[:, None, :], (B, num_shells, surface_dim)).astype(jnp.float32) * radial_profile).astype(target_dtype)

    # Subconscious deliberation cycles with ACT / Calibrated Confidence-Gated PonderNet
    _want_conf_logits = bool(targets is not None and config is not None and getattr(config, "use_confidence_thinking", False))
    if _want_conf_logits:
        delib_drop_key = jax.random.fold_in(shortcut_dropout_key, 1) if shortcut_dropout_key is not None else None
        state, ponder_cost, energy_loss, delib_halt_logits = deliberate_cycles_jax(
            params,
            state,
            buffers,
            config=config,
            is_training=True,
            sensory_kv=sensory_kv,
            return_energy=True,
            mesh=mesh,
            keys_pre_rotated=delib_keys_pre_rotated,
            return_halt_logits=True,
            shortcut_dropout_key=delib_drop_key,
            attn_mask=prompt_valid,
            use_remat=use_remat,
        )
    else:
        delib_halt_logits = None
        delib_drop_key = jax.random.fold_in(shortcut_dropout_key, 1) if (targets is not None and shortcut_dropout_key is not None) else None
        state, ponder_cost, energy_loss = deliberate_cycles_jax(
            params,
            state,
            buffers,
            config=config,
            is_training=(targets is not None),
            sensory_kv=sensory_kv,
            return_energy=True,
            mesh=mesh,
            keys_pre_rotated=delib_keys_pre_rotated,
            shortcut_dropout_key=delib_drop_key,
            attn_mask=prompt_valid,
            use_remat=use_remat,
        )

    # Initial executive plan and refractory trace
    init_plan = jnp.zeros((B, surface_dim), dtype=target_dtype)
    if persona_id is not None and "motor.persona_embeddings" in params:
        p_idx = jnp.clip(persona_id, 0, params["motor.persona_embeddings"].shape[0] - 1)
        p_emb = params["motor.persona_embeddings"][p_idx].astype(target_dtype)
        p_scale = params.get("motor.persona_scale", jnp.array(0.5, dtype=jnp.float32)).astype(target_dtype)
        init_plan = init_plan + p_scale * p_emb[None, :]
    # When training (teacher-forced MLE), disable refractory penalty so loss accurately reflects true likelihood
    if targets is not None:
        init_refractory = None
        repetition_penalty = 1.0
    else:
        init_refractory = jnp.zeros((B, vocab_size), dtype=target_dtype)
    init_thought = jnp.zeros((B, surface_dim), dtype=target_dtype)

    # Pillar 2: Dynamic Answer-Anchor Loss Weighting (AALW) or Teacher Digested Weights
    if target_weights is not None:
        target_weights = target_weights[:, :target_len].astype(jnp.float32)
    elif targets is not None and use_anchor_loss:
        tgt_cur = targets[:, :target_len]
        is_anchor = (tgt_cur == anchor_token_id)
        after_anchor = (jnp.cumsum(is_anchor.astype(jnp.int32), axis=-1) > 0)
        has_anchor = jnp.any(is_anchor, axis=-1, keepdims=True)
        base_w = jnp.where(has_anchor, jnp.where(after_anchor, anchor_weight, 1.0), anchor_weight)
        valid_mask = (tgt_cur >= 0) & (tgt_cur != -100)
        target_weights = jnp.where(valid_mask, base_w, 0.0).astype(jnp.float32)
    elif targets is not None:
        target_weights = (targets[:, :target_len] >= 0).astype(jnp.float32)
    else:
        target_weights = None

    # Build strictly non-leaking prev_tokens[0..target_len-1] aligned 1:1 with emission step 0..target_len-1
    if feedback_tokens is None and targets is not None:
        bos_pad = jnp.full((B, 1), -100, dtype=targets.dtype)
        if target_len > 1:
            prev_tokens = jnp.concatenate([bos_pad, targets[:, :target_len - 1]], axis=1)
        else:
            prev_tokens = bos_pad[:, :target_len]
    elif feedback_tokens is not None:
        fb_slice = feedback_tokens[:, :target_len]
        if feedback_is_shifted:
            prev_tokens = fb_slice
        else:
            bos_pad = jnp.full((B, 1), -100, dtype=fb_slice.dtype)
            prev_tokens = jnp.concatenate([bos_pad, fb_slice[:, :target_len - 1]], axis=1) if target_len > 1 else bos_pad[:, :target_len]
    else:
        prev_tokens = None

    # Track independent tri-head affine scale specialization strictly without target leakage
    th_start = (getattr(config, "think_token_id", None) or 29) if config is not None else 29
    th_end = (getattr(config, "think_end_token_id", None) or 30) if config is not None else 30
    act_start = (getattr(config, "tool_token_id", None) or getattr(config, "act_token_id", None) or 31) if config is not None else 31
    act_end = (getattr(config, "tool_end_token_id", None) or getattr(config, "act_end_token_id", None) or 32) if config is not None else 32

    # Check whether prompt had unclosed think or act tokens
    if prompts is not None and prompts.ndim == 2:
        prompt_th_unclosed = (jnp.sum(prompts == th_start, axis=-1) > jnp.sum(prompts == th_end, axis=-1))
        prompt_ac_unclosed = (jnp.sum(prompts == act_start, axis=-1) > jnp.sum(prompts == act_end, axis=-1))
    else:
        prompt_th_unclosed = jnp.zeros((B,), dtype=bool)
        prompt_ac_unclosed = jnp.zeros((B,), dtype=bool)

    aff_base = params["motor.affine_scale"][None, None, :].astype(target_dtype)
    aff_th = params.get("motor.affine_think")
    aff_ac = params.get("motor.affine_act")
    aff_an = params.get("motor.affine_answer")
    if prev_tokens is not None and aff_th is not None and aff_ac is not None and aff_an is not None:
        is_th_start = (prev_tokens == th_start).astype(jnp.int32)
        is_th_end = (prev_tokens == th_end).astype(jnp.int32)
        is_ac_start = (prev_tokens == act_start).astype(jnp.int32)
        is_ac_end = (prev_tokens == act_end).astype(jnp.int32)

        th_depth = jnp.cumsum(is_th_start - is_th_end, axis=-1) + prompt_th_unclosed[:, None].astype(jnp.int32)
        in_th = th_depth > 0

        ac_depth = jnp.cumsum(is_ac_start - is_ac_end, axis=-1) + prompt_ac_unclosed[:, None].astype(jnp.int32)
        in_ac = ac_depth > 0

        in_an = (~in_th) & (~in_ac)

        m_th = in_th[:, :, None].astype(target_dtype)
        m_ac = in_ac[:, :, None].astype(target_dtype)
        m_an = in_an[:, :, None].astype(target_dtype)

        head_mod = (
            m_th * aff_th[None, None, :].astype(target_dtype)
            + m_ac * aff_ac[None, None, :].astype(target_dtype)
            + m_an * aff_an[None, None, :].astype(target_dtype)
        )
        per_token_affine = aff_base * head_mod
    else:
        per_token_affine = aff_base

    prompt_k, prompt_v = sensory_kv
    num_heads = prompt_k.shape[1]
    head_dim = prompt_k.shape[3]

    if prev_tokens is not None:
        safe_feed = jnp.maximum(prev_tokens, 0)
        valid_feed = (prev_tokens >= 0)[:, :, None].astype(target_dtype)
        target_valid = (prev_tokens >= 0)[:, None, None, :]  # [B, 1, 1, target_len]
        eg_prefix_toks = (
            prompts[:, -3:]
            if (prompts is not None and prompts.ndim == 2 and prompts.dtype in (jnp.int32, jnp.int64))
            else None
        )
        _tail_len = target_len - 1
        _pad_tail = (128 - (_tail_len % 128)) % 128 if _tail_len >= 127 else 0
        if feedback_tokens is None or (not feedback_is_shifted):
            # Slot 0 is statically -100 (silence). Encoding safe_feed[:, 1:] with attn_mask=None
            # prevents slot-0 contamination while preserving fused zero-HBM TPU dot_product_attention.
            # When _tail_len >= 127 (e.g. 2047 -> 2048), pad trailing dummy slot for 128-aligned MXU/FlashAttention;
            # both causal attention and causal Engram strictly ignore trailing dummy positions.
            if target_len > 1:
                _tail_in = (
                    jnp.concatenate([safe_feed[:, 1:], jnp.zeros((B, _pad_tail), dtype=safe_feed.dtype)], axis=1)
                    if _pad_tail > 0
                    else safe_feed[:, 1:]
                )
                tf_flux_tail, (tf_k_tail, tf_v_tail) = encode_sensory(
                    params,
                    _tail_in,
                    config=config,
                    pos_offset=resp_pos_offset + 1,
                    is_causal=True,
                    attn_mask=None,
                    use_remat=use_sensory_remat,
                    mesh=mesh,
                    prefix_tokens=eg_prefix_toks,
                )
                if _pad_tail > 0:
                    tf_flux_tail = tf_flux_tail[:, :_tail_len, :]
                    tf_k_tail = tf_k_tail[:, :, :_tail_len, :]
                    tf_v_tail = tf_v_tail[:, :, :_tail_len, :]
                tf_flux = jnp.concatenate([jnp.zeros((B, 1, surface_dim), dtype=tf_flux_tail.dtype), tf_flux_tail], axis=1)
                tf_k = jnp.concatenate([jnp.zeros((B, num_heads, 1, head_dim), dtype=tf_k_tail.dtype), tf_k_tail], axis=2)
                tf_v = jnp.concatenate([jnp.zeros((B, num_heads, 1, head_dim), dtype=tf_v_tail.dtype), tf_v_tail], axis=2)
            else:
                tf_flux = jnp.zeros((B, 1, surface_dim), dtype=target_dtype)
                tf_k = jnp.zeros((B, num_heads, 1, head_dim), dtype=target_dtype)
                tf_v = jnp.zeros((B, num_heads, 1, head_dim), dtype=target_dtype)
        else:
            # Shifted feedback: keep safe_feed[:, 1:] fast path when slot 0 is silence (-100) across batch;
            # otherwise encode all slots including slot 0 with target_valid masking.
            if target_len > 1:
                def _enc_shifted_sil0(_):
                    _tail_in = (
                        jnp.concatenate([safe_feed[:, 1:], jnp.zeros((B, _pad_tail), dtype=safe_feed.dtype)], axis=1)
                        if _pad_tail > 0 else safe_feed[:, 1:]
                    )
                    _tail_mask_base = target_valid[:, :, :, 1:].at[:, :, :, 0].set(True)
                    _tail_mask = (
                        jnp.concatenate([_tail_mask_base, jnp.zeros((B, 1, 1, _pad_tail), dtype=jnp.bool_)], axis=-1)
                        if _pad_tail > 0 else _tail_mask_base
                    )
                    _f, (_k, _v) = encode_sensory(
                        params, _tail_in, config=config, pos_offset=resp_pos_offset + 1,
                        is_causal=True, attn_mask=_tail_mask, use_remat=use_sensory_remat,
                        mesh=mesh, prefix_tokens=eg_prefix_toks,
                    )
                    if _pad_tail > 0:
                        _f, _k, _v = _f[:, :_tail_len, :], _k[:, :, :_tail_len, :], _v[:, :, :_tail_len, :]
                    return (
                        jnp.concatenate([jnp.zeros((B, 1, surface_dim), dtype=target_dtype), _f.astype(target_dtype)], axis=1),
                        jnp.concatenate([jnp.zeros((B, num_heads, 1, head_dim), dtype=target_dtype), _k.astype(target_dtype)], axis=2),
                        jnp.concatenate([jnp.zeros((B, num_heads, 1, head_dim), dtype=target_dtype), _v.astype(target_dtype)], axis=2),
                    )

                def _enc_shifted_full(_):
                    _f, (_k, _v) = encode_sensory(
                        params, safe_feed, config=config, pos_offset=resp_pos_offset,
                        is_causal=True, attn_mask=target_valid, use_remat=use_sensory_remat,
                        mesh=mesh, prefix_tokens=eg_prefix_toks,
                    )
                    return _f.astype(target_dtype), _k.astype(target_dtype), _v.astype(target_dtype)

                tf_flux, tf_k, tf_v = lax.cond(jnp.all(prev_tokens[:, 0] < 0), _enc_shifted_sil0, _enc_shifted_full, None)
            else:
                def _enc_shifted_one(_):
                    _f, (_k, _v) = encode_sensory(
                        params, safe_feed, config=config, pos_offset=resp_pos_offset,
                        is_causal=True, attn_mask=target_valid, use_remat=use_sensory_remat,
                        mesh=mesh, prefix_tokens=eg_prefix_toks,
                    )
                    return _f.astype(target_dtype), _k.astype(target_dtype), _v.astype(target_dtype)

                tf_flux, tf_k, tf_v = lax.cond(
                    jnp.all(prev_tokens[:, 0] < 0),
                    lambda _: (
                        jnp.zeros((B, 1, surface_dim), dtype=target_dtype),
                        jnp.zeros((B, num_heads, 1, head_dim), dtype=target_dtype),
                        jnp.zeros((B, num_heads, 1, head_dim), dtype=target_dtype),
                    ),
                    _enc_shifted_one,
                    None,
                )
        valid_kv = (prev_tokens >= 0)[:, None, :, None].astype(target_dtype)
        tf_flux = (tf_flux * valid_feed).astype(target_dtype)
        tf_k = (tf_k * valid_kv).astype(target_dtype)
        tf_v = (tf_v * valid_kv).astype(target_dtype)

        # Causal Key/Value Accumulation:
        # Prompt keys [B, H, total_prompt_L, head_dim] + prev_tokens keys [B, H, target_len, head_dim]
        # When prompt_k (mem_kv + prompt) is already RoPE-rotated, rotate only the unrotated tf_k suffix
        # at offset total_prompt_L so downstream _emit and pure_teacher_forcing never double-rotate keys.
        if delib_keys_pre_rotated and config is not None and config.use_rope:
            tf_k_aligned = apply_rope(
                tf_k,
                total_prompt_L + jnp.arange(tf_k.shape[2], dtype=jnp.int32),
                theta=config.rope_theta,
            ).astype(prompt_k.dtype)
        else:
            tf_k_aligned = tf_k
        causal_keys = jnp.concatenate([prompt_k, tf_k_aligned], axis=2)
        causal_values = jnp.concatenate([prompt_v, tf_v], axis=2)

        all_valid = jnp.concatenate([prompt_valid, target_valid], axis=-1)  # [B, 1, 1, total_prompt_L + target_len]
    else:
        causal_keys, causal_values = prompt_k, prompt_v
        tf_flux = jnp.zeros((B, target_len, surface_dim), dtype=target_dtype)
        all_valid = prompt_valid

    def _emit(carry, step_idx):
        cur_state, cur_trace, cur_plan, prev_thought = carry
        tf_aud = tf_flux[:, step_idx, :]
        internal_feed = jnp.where(step_idx == 0, 0.0, prev_thought)

        if deliberation_mode == "interleaved":
            is_delib = (step_idx % interleave_stride) == 1
            step_p = jnp.where(is_delib, sampling_p, 1.0)
            feed = step_p * tf_aud + (1.0 - step_p) * internal_feed
        elif deliberation_mode == "predictive_coding":
            feed = jnp.where(step_idx == 0, tf_aud, internal_feed + predictive_gain * (tf_aud - internal_feed))
        else:
            feed = sampling_p * tf_aud + (1.0 - sampling_p) * internal_feed

        # Causal Attention Mask: prev_tokens[0..step_idx] (up to total_prompt_L + step_idx) strictly precede targets[step_idx]
        total_len = causal_keys.shape[2]
        pos = jnp.arange(total_len)
        causal_mask = (pos <= (total_prompt_L + step_idx))[None, None, None, :]
        step_mask = all_valid & causal_mask

        step_aff = per_token_affine[:, step_idx, :] if per_token_affine is not None else None
        logits, nxt_s, nxt_t, nxt_p = emit_step(
            params,
            cur_state,
            (causal_keys, causal_values),
            cur_plan,
            cur_trace,
            step_idx,
            buffers,
            config=config,
            auditory_feedback=feed,
            repetition_penalty=repetition_penalty,
            attn_mask=step_mask,
            encephalization_alpha=encephalization_alpha,
            query_position=total_prompt_L + step_idx,
            affine_scale=step_aff,
            keys_pre_rotated=delib_keys_pre_rotated,
        )

        # Scheduled sampling re-afference using full sensory encoder (position + SwiGLU aligned)
        if pitfall_prob > 0.0:
            top2 = lax.top_k(logits, 2)[1]
            hash_val = jnp.sin(step_idx * 12.9898 + 78.233) * 43758.5453
            pitfall_mask = (hash_val - jnp.floor(hash_val)) < pitfall_prob
            tok_idx = lax.stop_gradient(jnp.where(pitfall_mask, top2[:, 1], top2[:, 0]))
        else:
            tok_idx = lax.stop_gradient(jnp.argmax(logits, axis=-1))
        tok_flux, _ = encode_sensory(params, tok_idx[:, None], config=config, pos_offset=total_prompt_L + step_idx)
        nxt_thought = lax.stop_gradient(tok_flux[:, 0, :]).astype(target_dtype)

        # Enforce exact carry type alignment
        nxt_s = nxt_s.astype(target_dtype)
        nxt_p = nxt_p.astype(target_dtype)
        if nxt_t is not None:
            nxt_t = nxt_t.astype(target_dtype)

        if targets is not None:
            cur_target = targets[:, step_idx]
            logits_f32 = logits.astype(jnp.float32)
            lse = jax.nn.logsumexp(logits_f32, axis=-1)
            safe_targets = jnp.maximum(cur_target, 0)
            tgt_logits = jnp.take_along_axis(logits_f32, safe_targets[:, None], axis=-1).squeeze(-1)
            ce_c = lse - tgt_logits
            mask_t = (cur_target >= 0).astype(jnp.float32)
            cur_w = target_weights[:, step_idx] if target_weights is not None else mask_t
            eff_w = mask_t * cur_w
            step_loss, _ = _compute_token_ce_and_z_loss(ce_c, lse, mask_t, eff_w, config)
            if deliberation_mode == "predictive_coding":
                thought_err = jnp.mean((prev_thought.astype(jnp.float32) - lax.stop_gradient(tf_aud.astype(jnp.float32))) ** 2, axis=-1)
                step_loss = step_loss + (0.1 * thought_err * eff_w * (step_idx > 0).astype(jnp.float32))
            return (nxt_s, nxt_t, nxt_p, nxt_thought), (step_loss, eff_w, ce_c * eff_w)

        return (nxt_s, nxt_t, nxt_p, nxt_thought), logits

    # Autoregressive Generation Engine with Unified Pre-Rotated Causal Motor + Sensory KV Cache
    if targets is None and feedback_tokens is None:
        num_sens_layers = max(1, int(getattr(config, "num_sensory_layers", 1))) if config is not None else 1
        use_rope_gen = bool(config is not None and config.use_rope)
        rope_theta_gen = config.rope_theta if config is not None else 500000.0
        total_kv_len = total_prompt_L + target_len
        prompt_k_rot = (
            prompt_k
            if (delib_keys_pre_rotated or not use_rope_gen)
            else apply_rope(prompt_k, jnp.arange(total_prompt_L, dtype=jnp.int32), theta=rope_theta_gen)
        )
        init_full_k = jnp.zeros((B, num_heads, total_kv_len, head_dim), dtype=target_dtype).at[:, :, :total_prompt_L, :].set(
            prompt_k_rot.astype(target_dtype)
        )
        init_full_v = jnp.zeros((B, num_heads, total_kv_len, head_dim), dtype=target_dtype).at[:, :, :total_prompt_L, :].set(
            prompt_v.astype(target_dtype)
        )
        init_full_k = constrain_sharding(init_full_k, ("fsdp", "mp", None, None), mesh)
        init_full_v = constrain_sharding(init_full_v, ("fsdp", "mp", None, None), mesh)
        init_sens_k_buf = jnp.zeros((num_sens_layers, B, num_heads, target_len, head_dim), dtype=target_dtype)
        init_sens_v_buf = jnp.zeros((num_sens_layers, B, num_heads, target_len, head_dim), dtype=target_dtype)
        init_sens_valid = jnp.zeros((B, 1, 1, target_len), dtype=bool)
        # Align with prev_tokens: slot 0 is the step-0 silence placeholder (masked out)
        target_gen_valid = jnp.concatenate(
            [jnp.zeros((B, 1, 1, 1), dtype=bool), jnp.ones((B, 1, 1, max(0, target_len - 1)), dtype=bool)], axis=-1
        ) if target_len > 1 else jnp.zeros((B, 1, 1, 1), dtype=bool)
        gen_valid = jnp.concatenate([prompt_valid, target_gen_valid], axis=-1)
        pos_kv_all = jnp.arange(total_kv_len, dtype=jnp.int32)

        init_engram_ctx_gen = init_engram_context_jax(
            B,
            config=config,
            prompt_ids=(prompts if (prompts is not None and prompts.ndim == 2 and prompts.dtype in (jnp.int32, jnp.int64)) else None),
        )

        def _emit_gen(carry, step_idx):
            cur_state, cur_trace, cur_plan, prev_thought, full_k_buf, full_v_buf, sens_k_buf, sens_v_buf, sens_valid, mode_th, mode_ac, eg_ctx = carry
            internal_feed = jnp.where(step_idx == 0, 0.0, prev_thought)
            step_mask = gen_valid & (pos_kv_all <= (total_prompt_L + step_idx))[None, None, None, :]

            if aff_th is not None and aff_ac is not None and aff_an is not None:
                head_mod = jnp.where(
                    mode_th[:, None],
                    aff_th[None, :],
                    jnp.where(
                        mode_ac[:, None],
                        aff_ac[None, :],
                        aff_an[None, :]
                    )
                ).astype(target_dtype)
                active_affine = aff_base.squeeze(1) * head_mod
            else:
                active_affine = aff_base.squeeze(1)

            logits, nxt_s, nxt_t, nxt_p = emit_step(
                params,
                cur_state,
                (full_k_buf, full_v_buf),
                cur_plan,
                cur_trace,
                step_idx,
                buffers,
                config=config,
                auditory_feedback=internal_feed,
                repetition_penalty=repetition_penalty,
                attn_mask=step_mask,
                encephalization_alpha=encephalization_alpha,
                query_position=total_prompt_L + step_idx,
                affine_scale=active_affine,
                keys_pre_rotated=True,
                mesh=mesh,
            )

            if temperature is not None and key is not None:
                step_key = jax.random.fold_in(key, step_idx)
                temp_f = jnp.asarray(temperature, dtype=jnp.float32)
                safe_temp = jnp.maximum(temp_f, 1e-4)
                scaled_logits = logits.astype(jnp.float32) / safe_temp
                sampled_tok = lax.stop_gradient(jax.random.categorical(step_key, scaled_logits, axis=-1))
                greedy_tok = lax.stop_gradient(jnp.argmax(logits, axis=-1))
                tok_idx = jnp.where(temp_f > 1e-4, sampled_tok, greedy_tok)
            else:
                tok_idx = lax.stop_gradient(jnp.argmax(logits, axis=-1))

            if seed_token_id is not None:
                tok_idx = jnp.where(
                    step_idx == 0,
                    jnp.asarray(seed_token_id, dtype=tok_idx.dtype),
                    tok_idx,
                )
            if prefill_tokens is not None:
                safe_pf_idx = jnp.minimum(step_idx, prefill_tokens.shape[1] - 1)
                pf_tok = prefill_tokens[:, safe_pf_idx]
                eff_pf_len = prefill_tokens.shape[1] if prefill_len is None else prefill_len
                eff_pf_len_arr = jnp.asarray(eff_pf_len, dtype=jnp.int32)
                is_pf_1d = (
                    (step_idx < eff_pf_len_arr)
                    if eff_pf_len_arr.ndim > 0
                    else jnp.broadcast_to(step_idx < eff_pf_len_arr, (B,))
                )
                tok_idx = jnp.where(is_pf_1d, pf_tok, tok_idx)
                # Keep refractory trace clean during prompt prefill (matches training where refractory_trace=None)
                nxt_t = jnp.where(is_pf_1d[:, None], cur_trace, nxt_t)
            # Insert at slot step_idx + 1 to align 1:1 with prev_tokens[1..] and run full cached sensory self-attention
            update_slot = jnp.minimum(step_idx + 1, target_len - 1)
            nxt_sens_valid = sens_valid.at[:, :, :, update_slot].set(True)
            sens_mask = nxt_sens_valid & (jnp.arange(target_len, dtype=jnp.int32)[None, None, None, :] <= update_slot)
            tok_flux, (new_k, new_v), nxt_sens_k, nxt_sens_v = _encode_sensory_cached_step(
                params,
                tok_idx[:, None],
                resp_pos_offset + step_idx + 1,
                sens_k_buf,
                sens_v_buf,
                sens_mask,
                config=config,
                cache_slot=update_slot,
                engram_ctx_tokens=eg_ctx,
            )
            nxt_eg_ctx = roll_engram_context_jax(eg_ctx, tok_idx)
            nxt_thought = lax.stop_gradient(tok_flux[:, 0, :]).astype(target_dtype)
            kv_write_pos = total_prompt_L + update_slot
            new_k_rot = apply_rope(new_k, kv_write_pos, theta=rope_theta_gen) if use_rope_gen else new_k
            new_k_rot = lax.stop_gradient(new_k_rot).astype(target_dtype)
            new_v = lax.stop_gradient(new_v).astype(target_dtype)
            nxt_sens_k = lax.stop_gradient(nxt_sens_k).astype(target_dtype)
            nxt_sens_v = lax.stop_gradient(nxt_sens_v).astype(target_dtype)

            nxt_full_k = lax.dynamic_update_slice(full_k_buf, new_k_rot, (0, 0, kv_write_pos, 0))
            nxt_full_v = lax.dynamic_update_slice(full_v_buf, new_v, (0, 0, kv_write_pos, 0))

            nxt_mode_th = (mode_th | (tok_idx == th_start)) & (tok_idx != th_end)
            nxt_mode_ac = (mode_ac | (tok_idx == act_start)) & (tok_idx != act_end)

            return (
                nxt_s.astype(target_dtype),
                nxt_t,
                nxt_p.astype(target_dtype),
                nxt_thought,
                nxt_full_k,
                nxt_full_v,
                nxt_sens_k,
                nxt_sens_v,
                nxt_sens_valid,
                nxt_mode_th,
                nxt_mode_ac,
                nxt_eg_ctx,
            ), (logits, tok_idx)

        _, (all_logits, all_toks) = lax.scan(
            _emit_gen,
            (
                state,
                init_refractory,
                init_plan,
                init_thought,
                init_full_k,
                init_full_v,
                init_sens_k_buf,
                init_sens_v_buf,
                init_sens_valid,
                prompt_th_unclosed,
                prompt_ac_unclosed,
                init_engram_ctx_gen,
            ),
            jnp.arange(target_len, dtype=jnp.int32),
        )
        if return_tokens:
            return jnp.swapaxes(all_logits, 0, 1), jnp.swapaxes(all_toks, 0, 1)
        return jnp.swapaxes(all_logits, 0, 1)

    # Use activation checkpointing (remat) for training to reduce HBM activation memory
    use_remat = bool(remat) and (_remat_mode != "false") and (targets is not None)
    use_per_tok_eff_cfg = bool(getattr(config, "use_per_token_efference", False)) if config is not None else False
    use_cent_readout_cfg = bool(getattr(config, "use_centralized_readout", True)) if config is not None else False
    use_sync_inward_cfg = bool(getattr(config, "use_sync_inward_cascade", False)) if config is not None else False
    # Vectorized Pure-TF precomputes cross-resonance queries before the token scan, which is
    # valid only when the query source shell is invariant across steps. When num_shells == 1 or
    # efference mutates S_0 (which also enters post-cascade surface when use_sync_inward_cascade=True),
    # cross-resonance depends serially on prior motor states -> use _emit.
    is_pure_tf = (
        (targets is not None)
        and (num_shells >= 2)
        and (not (use_per_tok_eff_cfg and (use_cent_readout_cfg or use_sync_inward_cfg)))
        and (
            pure_teacher_forcing is True
            or (
                (pure_teacher_forcing is not False)
                and (deliberation_mode in ("teacher_forcing", "pure_tf"))
            )
        )
    )

    if is_pure_tf:
        T = int(target_len)
        use_cent_readout = use_cent_readout_cfg
        use_core_coupling = bool(getattr(config, "use_sensory_core_coupling", False))
        use_par_plan = bool(getattr(config, "use_parallel_plan_scan", False)) and (not getattr(config, "use_per_token_efference", False))
        samp_p_f32 = jnp.clip(jnp.asarray(sampling_p, dtype=jnp.float32), 0.0, 1.0)
        samp_p_dt = samp_p_f32.astype(target_dtype)
        one_minus_p_dt = (1.0 - samp_p_f32).astype(target_dtype)
        use_self_feed_tf = (
            isinstance(sampling_p, jax.Array)
            or (float(sampling_p) < 1.0 - 1e-4)
        )

        # 1. Precompute all T normalized phase clocks and motor surface vectors outside scan
        max_phase = params["motor.phase_embed.weight"].shape[0]
        p_indices = jnp.clip(jnp.arange(T), 0, max_phase - 1)
        phases = params["motor.phase_embed.weight"][p_indices].astype(jnp.float32)
        p_norms = jnp.maximum(jnp.linalg.norm(phases, axis=-1, keepdims=True), 1e-6)
        p_scale_val = jnp.clip(
            params.get("motor.phase_scale", jnp.array(2.0, dtype=jnp.float32)), 0.05, 5.0
        ).astype(jnp.float32)
        p_scaled_all = (phases * (p_scale_val / p_norms)).astype(target_dtype)  # [T, D]

        use_shell_tap = getattr(config, "use_shell_tap", True) and (not use_cent_readout)
        use_balanced_shell_ro = bool(getattr(config, "use_balanced_shell_readout", False))
        w_shell_t = params["motor.shell_proj.weight"].T
        shell_scale_raw_dt = params["motor.shell_scale"].astype(target_dtype)
        if use_shell_tap:
            shell_weights = jax.nn.softmax(params["motor.shell_score"].astype(jnp.float32), axis=0).astype(target_dtype)
            norm_factor = math.sqrt(float(num_shells))
            shell_scale = (shell_scale_raw_dt * norm_factor).astype(target_dtype)
            w_shell_scaled = (w_shell_t * shell_scale).astype(target_dtype)
        else:
            shell_weights = jnp.zeros(num_shells, dtype=target_dtype)
            w_shell_scaled = jnp.zeros_like(w_shell_t)

        total_len = causal_keys.shape[2]
        keys_att = (
            causal_keys
            if (delib_keys_pre_rotated or config is None or not config.use_rope)
            else apply_rope(causal_keys, jnp.arange(total_len, dtype=jnp.int32), theta=config.rope_theta)
        )
        top_k_res = getattr(config, "top_k_resonance", 0) if config is not None else 0
        # When total_prompt_L == 1 and slot total_prompt_L (prev_tokens[:, 0] == -100) is statically False,
        # drop that single dead KV slot after RoPE alignment so Q_len == K_len == T (e.g. 2048 == 2048)
        # with query_pos_offset == 0 -> exact 128-aligned zero-pad TPU FlashAttention in probe & resonance!
        if (prev_tokens is not None) and (feedback_tokens is None or (not feedback_is_shifted)) and (total_prompt_L == 1) and (total_len > 1):
            dpa_keys = jnp.concatenate([keys_att[:, :, :1, :], keys_att[:, :, 2:, :]], axis=2)
            dpa_values = jnp.concatenate([causal_values[:, :, :1, :], causal_values[:, :, 2:, :]], axis=2)
            dpa_valid = jnp.concatenate([all_valid[:, :, :, :1], all_valid[:, :, :, 2:]], axis=-1)
            dpa_q_offset = 0
        else:
            dpa_keys = keys_att
            dpa_values = causal_values
            dpa_valid = all_valid
            dpa_q_offset = total_prompt_L
        mot_balance_loss = jnp.array(0.0, dtype=jnp.float32)
        fast_exit_logits_all = None

        if use_core_coupling:
            # T-chunked parallel per-token concentric core coupling from teacher-forced tf_flux.
            # Broadcasts `state` INSIDE the checkpointed chunk body rather than materializing
            # [B*T, K, D] upfront (saves 6.4+ GB/TPU on v5_base) and keeps axis 0 sharded on "fsdp".
            rad_prof = _compute_radial_profile_jax(num_shells, config=config, dtype=target_dtype)
            tf_seq_dt = constrain_sharding(tf_flux.astype(target_dtype), ("fsdp", None, None), mesh)
            fsdp_size = 1
            if mesh is not None:
                fsdp_size, _ = get_mesh_axis_sizes(mesh)
            local_b = max(1, B // max(1, fsdp_size))
            max_local_bt = 512 if num_shells >= 32 else (1024 if num_shells >= 16 else 2048)
            _n_delib_cpl = max(1, int(getattr(config, "thinking_cycles", 1)))
            if use_remat and _n_delib_cpl > 1:
                max_local_bt = max_local_bt * 4
            max_t_chunk = max(1, max_local_bt // local_b)
            if T <= max_t_chunk:
                t_chunk = T
            else:
                t_chunk = next(
                    (c for c in (2048, 1024, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1) if c <= max_t_chunk and T % c == 0),
                    1,
                )

            use_delib_probe_cpl = (
                bool(getattr(config, "use_deliberation_probe", False))
                and ("core.deliberation_probe.weight" in params)
                and ("core.deliberation_probe_norm.weight" in params)
            )
            use_dual_ground = bool(getattr(config, "use_dual_evidence_grounding", True)) and ("core.evidence_core_gate" in params)
            beta_core_val = (
                jnp.tanh(params.get("core.evidence_core_gate", jnp.zeros(1, dtype=jnp.float32))).astype(target_dtype)
                if use_dual_ground
                else jnp.zeros(1, dtype=target_dtype)
            )
            ev_scale_val = float(getattr(config, "sensory_evidence_core_scale", 0.05))

            if use_delib_probe_cpl:
                if getattr(config, "use_core_inquiry", True):
                    probe_in_all = state[:, None, 0, :] + (0.1 * tf_seq_dt * rad_prof[0, 0, 0])
                else:
                    probe_in_all = jnp.mean(state, axis=1)[:, None, :] + (0.1 * tf_seq_dt * jnp.mean(rad_prof))

                def _parallel_delib_probe(p_in_all):
                    qp_all = jnp.matmul(p_in_all, params["core.deliberation_probe.weight"].T).reshape(B, T, num_heads, head_dim)
                    qp_all = jnp.swapaxes(qp_all, 1, 2)
                    if config is not None and config.use_rope:
                        qp_all = apply_rope(qp_all, total_prompt_L + jnp.arange(T, dtype=jnp.int32), theta=config.rope_theta)
                    p_heads = _chunked_mha_jax(
                        qp_all,
                        dpa_keys,
                        dpa_values,
                        attn_mask=dpa_valid,
                        is_causal=True,
                        query_pos_offset=dpa_q_offset,
                        top_k_res=top_k_res,
                        chunk_size=512,
                        use_remat=use_remat,
                        mesh=mesh,
                    )
                    return rms_norm(p_heads, params["core.deliberation_probe_norm.weight"])

                # Single-level remat lives inside _chunked_mha_jax's 512-token chunk scan
                # (zero nested double-remat, 4x lower peak attention HBM during backprop).
                probe_seq = constrain_sharding(_parallel_delib_probe(probe_in_all), ("fsdp", None, None), mesh)
            else:
                probe_seq = None

            n_delib_so = max(1, int(getattr(config, "thinking_cycles", 1)))
            raw_bptt_so = int(getattr(config, "thinking_bptt_cycles", 0))
            bptt_cut_so = (n_delib_so - raw_bptt_so) if (targets is not None and 0 < raw_bptt_so < n_delib_so) else 0
            use_shell_outer = (
                use_sync_inward_cfg
                and ("core.sync_inward_alpha" in params)
                and (num_shells >= 2)
            )

            if use_shell_outer:
                # Shell-outer per-token core coupling (Transformer layer-major execution):
                # Processes up to 4096..16384 local tokens per block through Shell K-1 -> 0 so each
                # shell's weights load from HBM once per block at full MXU saturation, with per-shell
                # jax.checkpoint (zero nested remat) and linear shortcut-tract / shell-tap folding
                # (zero [K, B, T, D] st_out copy and 1 shell_tap matmul instead of K).
                K_so = num_shells
                src_idx_so, dst_idx_so = buffers
                alphas_so = _effective_sync_inward_alphas(params, config, target_dtype)
                betas_so = jax.nn.sigmoid(params["core.sync_inward_beta"]).astype(target_dtype)
                s_mix_so = _effective_shortcut_mix_scale(params, config, target_dtype)
                use_swiglu_so = bool(getattr(config, "use_swiglu", True))
                use_convex_inward_so = bool(getattr(config, "use_convex_inward_cascade", False))
                sync_norm_w_so = params["core.sync_inward_norm.weight"]
                phi_g_so = params["core.sync_inward_phi.w_gate"]
                phi_v_so = params["core.sync_inward_phi.w_val"]
                phi_d_so = params["core.sync_inward_phi.w_down"]
                intra_n_so = params["core.intra_norms.weight"]
                intra_g_so = params["core.intra_swiglu.w_gate"]
                intra_v_so = params["core.intra_swiglu.w_val"]
                intra_d_so = params["core.intra_swiglu.w_down"]
                gains_so = _effective_shell_gains(params, config, target_dtype)
                rad_norm_w_so = params["core.radial_norm.weight"]

                tf_drop_key_base = jax.random.fold_in(shortcut_dropout_key, 2) if shortcut_dropout_key is not None else None
                tf_drop_key = (
                    jax.random.fold_in(tf_drop_key_base, n_delib_so - 1)
                    if (tf_drop_key_base is not None and n_delib_so > 1)
                    else tf_drop_key_base
                )
                t_total_so = int(params["core.shortcut_gate"].shape[0])
                is_low_rank_so = ("core.shortcut_down" in params) and ("core.shortcut_up" in params)
                use_dyn_mot_so = (
                    config is not None
                    and getattr(config, "use_dynamic_mot", False)
                    and ("core.shortcut_router.weight" in params)
                )
                use_fast_exit_so = (
                    config is not None
                    and bool(getattr(config, "use_shortcut_fast_exit", False))
                    and ("core.shortcut_fast_gate.weight" in params)
                    and ("core.shortcut_fast_down" in params)
                    and ("core.shortcut_fast_up" in params)
                )
                fast_drop_key_so = jax.random.fold_in(tf_drop_key, 777) if tf_drop_key is not None else None
                inner_end_so = max(2, K_so // 2)
                raw_score_so = params.get("motor.shell_score")
                if raw_score_so is not None and raw_score_so.shape[0] >= inner_end_so:
                    inner_w_so = jax.nn.softmax(raw_score_so[1:inner_end_so].astype(jnp.float32), axis=0)
                else:
                    inner_w_so = jnp.full((inner_end_so - 1,), 1.0 / float(inner_end_so - 1), dtype=jnp.float32)
                sf_shell_w_so = jnp.zeros((K_so,), dtype=jnp.float32).at[1:inner_end_so].set(inner_w_so)
                sp_shell_w_so = shell_weights.astype(jnp.float32) if use_shell_tap else jnp.zeros((K_so,), dtype=jnp.float32)
                c0_shell_w_so = jnp.zeros((K_so,), dtype=jnp.float32).at[0].set(1.0)

                if not use_dyn_mot_so:
                    cond_so_f32 = _apply_shortcut_tract_dropout(
                        jax.nn.sigmoid(_effective_shortcut_gate(params, config)),
                        config,
                        tf_drop_key,
                    )
                    if config is not None and getattr(config, "use_sparse_mot", False):
                        k_tr_so = min(int(getattr(config, "top_k_tracts", 8)), cond_so_f32.shape[0])
                        if k_tr_so < cond_so_f32.shape[0]:
                            tr_cond_f32, tr_idx_so = lax.top_k(cond_so_f32, k_tr_so)
                            tr_cond_so = _cap_shortcut_conductances(tr_cond_f32, config).astype(target_dtype)
                            tr_src_so = src_idx_so[tr_idx_so]
                            tr_dst_so = dst_idx_so[tr_idx_so]
                        else:
                            tr_cond_so = _cap_shortcut_conductances(cond_so_f32, config).astype(target_dtype)
                            tr_idx_so, tr_src_so, tr_dst_so = None, src_idx_so, dst_idx_so
                    else:
                        tr_cond_so = _cap_shortcut_conductances(cond_so_f32, config).astype(target_dtype)
                        tr_idx_so, tr_src_so, tr_dst_so = None, src_idx_so, dst_idx_so
                    tr_scale_so = (s_mix_so * tr_cond_so).astype(target_dtype)
                    tr_w_c0_so = c0_shell_w_so[tr_dst_so]
                    tr_w_sf_so = sf_shell_w_so[tr_dst_so]
                    tr_w_sp_so = sp_shell_w_so[tr_dst_so]

                state_rev_so = jnp.swapaxes(state[:, :-1, :], 0, 1)[::-1]  # [K-1, B, D]
                rad_rev_so = rad_prof[0, :-1, 0][::-1]  # [K-1]
                k_indices_so = jnp.arange(K_so - 2, -1, -1, dtype=jnp.int32)
                core_ev_scale_rev_so = jnp.where(
                    k_indices_so == 0,
                    beta_core_val * ev_scale_val,
                    0.0,
                ).astype(target_dtype)
                _mp_so = get_mesh_axis_sizes(mesh)[1] if mesh is not None else 1
                _fuse_so_gv = (_mp_so <= 1) and use_swiglu_so
                phi_gv_so = jnp.concatenate([phi_g_so, phi_v_so], axis=-1) if _fuse_so_gv else phi_g_so
                intra_gv_so = jnp.concatenate([intra_g_so, intra_v_so], axis=-1) if _fuse_so_gv else intra_g_so
                router_w_so_dt = params["core.shortcut_router.weight"].astype(target_dtype) if use_dyn_mot_so else None

                # Stream reversed per-shell weights through lax.scan xs (axis 0 unsharded in FSDP)
                # so XLA pipelines 1-shell AllGathers behind compute and eliminates dynamic scatter-add grads.
                # Eliminate the full [K, N_tok, D] work_kn buffer:
                #   1. Accumulate c0_base, sf_base, sp_base inline across K-1..0 (zero [K, N_tok, D] copy).
                #   2. Retain RMS-normalized h_k ONLY for source shells 0..k_src_keep-1 (splitting outer
                #      non-source shells into a zero-output scan so shells k_src_keep..K-1 never allocate
                #      any stacked buffer or backward cotangent buffer).
                #   3. For Dynamic MoT, eliminate the [N_tok, K, T] all_scores FP32 buffer completely.
                _src_is_concrete = isinstance(src_idx_so, (np.ndarray, list, tuple)) or (
                    isinstance(src_idx_so, jax.Array) and not isinstance(src_idx_so, jax.core.Tracer)
                )
                if _src_is_concrete:
                    _src_np_so = np.asarray(src_idx_so, dtype=np.int32).reshape(-1)
                    k_src_keep_so = max(1, min(K_so, int(_src_np_so.max()) + 1)) if _src_np_so.size > 0 else 1
                else:
                    _src_np_so = None
                    k_src_keep_so = (
                        (K_so - 2)
                        if (bool(getattr(config, "use_outward_only_tracts", False)) and K_so >= 3)
                        else K_so
                    )
                n_inner_src_so = min(K_so - 1, k_src_keep_so)
                n_outer_nosrc_so = (K_so - 1) - n_inner_src_so
                _keep_top_src_so = k_src_keep_so >= K_so

                shell_scan_xs_so = (
                    state_rev_so,
                    rad_rev_so,
                    core_ev_scale_rev_so,
                    alphas_so[::-1],
                    betas_so[::-1],
                    phi_gv_so[::-1],
                    phi_v_so[::-1],
                    phi_d_so[::-1],
                    intra_n_so[:-1][::-1],
                    intra_gv_so[:-1][::-1],
                    intra_v_so[:-1][::-1],
                    intra_d_so[:-1][::-1],
                    gains_so[:-1][::-1],
                    sf_shell_w_so[:-1][::-1],
                    sp_shell_w_so[:-1][::-1],
                )
                outer_scan_xs_so = tuple(x[:n_outer_nosrc_so] for x in shell_scan_xs_so)
                inner_scan_xs_so = tuple(x[n_outer_nosrc_so:] for x in shell_scan_xs_so)

                if use_dyn_mot_so and (_src_np_so is not None):
                    _dyn_src_groups_so = []
                    _dyn_perm_list = []
                    for _s_id in sorted(set(int(v) for v in _src_np_so)):
                        if 0 <= _s_id < k_src_keep_so:
                            _t_ids = np.where(_src_np_so == _s_id)[0].astype(np.int32)
                            if _t_ids.size > 0:
                                # h_src_buf is stored in descending shell order: shell s is at index (k_src_keep_so - 1) - s
                                _dyn_src_groups_so.append(((k_src_keep_so - 1) - _s_id, _t_ids))
                                _dyn_perm_list.append(_t_ids)
                    if _dyn_perm_list:
                        _dyn_cat_ids = np.concatenate(_dyn_perm_list, axis=0)
                        _dyn_inv_arr = np.argsort(_dyn_cat_ids).astype(np.int32)
                        _dyn_inv_perm_so = (
                            None
                            if np.array_equal(_dyn_inv_arr, np.arange(_dyn_inv_arr.shape[0], dtype=np.int32))
                            else _dyn_inv_arr
                        )
                    else:
                        _dyn_inv_perm_so = None
                else:
                    _dyn_src_groups_so = None
                    _dyn_inv_perm_so = None

                def _run_shell_outer_block(tf_b, pr_b):
                    tb_so = int(tf_b.shape[1])
                    n_tok_so = B * tb_so

                    def _eval_top(s_top):
                        s_top = constrain_sharding(s_top, ("fsdp", None), mesh)
                        st_f32 = s_top.astype(jnp.float32)
                        ht = (st_f32 * jax.lax.rsqrt(jnp.mean(jnp.square(st_f32), axis=-1, keepdims=True) + 1e-6) * intra_n_so[K_so - 1][None, :].astype(jnp.float32)).astype(target_dtype)
                        if _fuse_so_gv:
                            gr, vt = jnp.split(jnp.matmul(ht, intra_gv_so[K_so - 1]), 2, axis=-1)
                            dt = jnp.matmul(jax.nn.silu(gr) * vt, intra_d_so[K_so - 1])
                        else:
                            gt = constrain_sharding(jax.nn.silu(jnp.matmul(ht, intra_g_so[K_so - 1])), ("fsdp", "mp"), mesh)
                            dt = jnp.matmul(gt * constrain_sharding(jnp.matmul(ht, intra_v_so[K_so - 1]), ("fsdp", "mp"), mesh), intra_d_so[K_so - 1]) if use_swiglu_so else jnp.matmul(gt, intra_d_so[K_so - 1])
                        return constrain_sharding(s_top + dt * gains_so[K_so - 1], ("fsdp", None), mesh)

                    def _eval_shell_k(x_kp1, s_k_in, a_k, b_k, phi_g_or_gv_k, phi_v_k, phi_d_k, intra_n_k, intra_g_or_gv_k, intra_v_k, intra_d_k, gain_k):
                        x_kp1 = constrain_sharding(x_kp1, ("fsdp", None), mesh)
                        s_k_in = constrain_sharding(s_k_in, ("fsdp", None), mesh)
                        n_kp1 = rms_norm(x_kp1, sync_norm_w_so)
                        if _fuse_so_gv:
                            pgr, pv = jnp.split(jnp.matmul(n_kp1, phi_g_or_gv_k), 2, axis=-1)
                            phi_k = jnp.matmul(jax.nn.silu(pgr) * pv, phi_d_k)
                        else:
                            pg = constrain_sharding(jax.nn.silu(jnp.matmul(n_kp1, phi_g_or_gv_k)), ("fsdp", "mp"), mesh)
                            pv = constrain_sharding(jnp.matmul(n_kp1, phi_v_k), ("fsdp", "mp"), mesh)
                            phi_k = jnp.matmul(pg * pv, phi_d_k)
                        msg_k = a_k * (b_k * x_kp1 + (1.0 - b_k) * phi_k)
                        s_k = ((1.0 - a_k) * s_k_in + msg_k) if use_convex_inward_so else (s_k_in + msg_k)
                        sf32 = s_k.astype(jnp.float32)
                        hk = (sf32 * jax.lax.rsqrt(jnp.mean(jnp.square(sf32), axis=-1, keepdims=True) + 1e-6) * intra_n_k[None, :].astype(jnp.float32)).astype(target_dtype)
                        if _fuse_so_gv:
                            gkr, vk = jnp.split(jnp.matmul(hk, intra_g_or_gv_k), 2, axis=-1)
                            dk = jnp.matmul(jax.nn.silu(gkr) * vk, intra_d_k)
                        else:
                            gk = constrain_sharding(jax.nn.silu(jnp.matmul(hk, intra_g_or_gv_k)), ("fsdp", "mp"), mesh)
                            dk = jnp.matmul(gk * constrain_sharding(jnp.matmul(hk, intra_v_k), ("fsdp", "mp"), mesh), intra_d_k) if use_swiglu_so else jnp.matmul(gk, intra_d_k)
                        return constrain_sharding(s_k + dk * gain_k, ("fsdp", None), mesh)

                    # Multi-cycle shell_outer: run cycles 0..C-2 with fused per-shell weights loaded ONCE per cycle
                    # (instead of 32x per cycle in _couple_step), then feed final cycle into zero-work_kn readout.
                    mc_state_kn = None
                    if n_delib_so > 1:
                        init_bt = state[:, None, :, :] + (0.1 * tf_b[:, :, None, :] * rad_prof[None, :, :, :])
                        if use_delib_probe_cpl and pr_b is not None:
                            if use_dual_ground:
                                c0_p = init_bt[:, :, :1, :] + beta_core_val * ev_scale_val * pr_b[:, :, None, :]
                                cm_p = init_bt[:, :, -1:, :] + ev_scale_val * pr_b[:, :, None, :]
                                init_bt = jnp.concatenate([c0_p, init_bt[:, :, 1:-1, :], cm_p], axis=2) if K_so > 2 else jnp.concatenate([c0_p, cm_p], axis=2)
                            else:
                                init_bt = jnp.concatenate([init_bt[:, :, :-1, :], init_bt[:, :, -1:, :] + 0.1 * pr_b[:, :, None, :]], axis=2)
                        init_kn = constrain_sharding(jnp.swapaxes(init_bt.reshape(n_tok_so, K_so, surface_dim), 0, 1), (None, "fsdp", None), mesh)
                        _use_loop_delta_so = bool(getattr(config, "use_adaptive_loop_delta", False))
                        _loop_decay_so = float(getattr(config, "contractive_delib_decay", 0.75))
                        _loop_norm_clamp_so = bool(getattr(config, "preserve_shell_norm_clamp", True)) and _use_loop_delta_so
                        _init_scale_kn = (
                            jnp.sqrt(jnp.sum(jnp.square(init_kn.astype(jnp.float32)), axis=-1, keepdims=True) + 1e-8).astype(target_dtype)
                            if _loop_norm_clamp_so
                            else None
                        )
                        _mc_sh_fn = jax.checkpoint(lambda x, xs: _eval_shell_k(x, *xs)) if use_remat else (lambda x, xs: _eval_shell_k(x, *xs))
                        _mc_top_fn = jax.checkpoint(_eval_top) if use_remat else _eval_top
                        _mc_w_xs = shell_scan_xs_so[3:-2]

                        def _mc_cycle(curr_kn, cyc_idx):
                            s_top_c = _mc_top_fn(curr_kn[K_so - 1])
                            _, inner_rev_c = lax.scan(lambda x, xs: (lambda o: (o, o))(_mc_sh_fn(x, xs)), s_top_c, (curr_kn[:-1][::-1], *_mc_w_xs))
                            wk_nk = jnp.swapaxes(jnp.concatenate([inner_rev_c[::-1], s_top_c[None, :, :]], axis=0), 0, 1)
                            h_rad_nk = rms_norm(wk_nk, rad_norm_w_so)
                            drop_c = jax.random.fold_in(tf_drop_key_base, cyc_idx) if tf_drop_key_base is not None else None
                            if use_fast_exit_so:
                                h_top_c = h_rad_nk[:, K_so - 1, :]
                                f_drop_c = jax.random.fold_in(drop_c, 777) if drop_c is not None else None
                                pe_c, _ = _compute_fast_exit_gate(h_top_c, params, config, dropout_key=f_drop_c)
                                fv_c = _apply_fast_exit_axon(s_top_c, h_top_c, params)
                                wk_tr = _apply_shortcut_tracts(wk_nk, h_rad_nk, params, src_idx_so, dst_idx_so, s_mix_so, target_dtype, config, shortcut_dropout_key=drop_c, cond_scale=(1.0 - pe_c))
                                wk_out = ((1.0 - pe_c[:, None, None].astype(target_dtype)) * wk_tr + pe_c[:, None, None].astype(target_dtype) * fv_c[:, None, :]).astype(target_dtype)
                            else:
                                wk_out = _apply_shortcut_tracts(wk_nk, h_rad_nk, params, src_idx_so, dst_idx_so, s_mix_so, target_dtype, config, shortcut_dropout_key=drop_c)
                            next_kn = jnp.swapaxes(wk_out, 0, 1)
                            if _use_loop_delta_so:
                                alpha_c = (_loop_decay_so ** cyc_idx).astype(target_dtype)
                                next_kn = curr_kn + alpha_c * (next_kn - curr_kn)
                                if _init_scale_kn is not None:
                                    n_up = jnp.sqrt(jnp.sum(jnp.square(next_kn.astype(jnp.float32)), axis=-1, keepdims=True) + 1e-8).astype(target_dtype)
                                    next_kn = ((next_kn / n_up) * _init_scale_kn).astype(target_dtype)
                            return constrain_sharding(next_kn, (None, "fsdp", None), mesh), None

                        mc_state_kn = init_kn
                        if bptt_cut_so > 0:
                            mc_state_kn, _ = lax.scan(_mc_cycle, mc_state_kn, jnp.arange(min(bptt_cut_so, n_delib_so - 1), dtype=jnp.int32))
                            mc_state_kn = lax.stop_gradient(mc_state_kn)
                        if bptt_cut_so < n_delib_so - 1:
                            mc_state_kn, _ = lax.scan(_mc_cycle, mc_state_kn, jnp.arange(bptt_cut_so, n_delib_so - 1, dtype=jnp.int32))

                    def _top_shell_step(tf_in, pr_in):
                        if mc_state_kn is not None:
                            return _eval_top(mc_state_kn[K_so - 1])
                        s_top_bt = state[:, None, K_so - 1, :] + (0.1 * rad_prof[0, K_so - 1, 0]) * tf_in
                        if use_delib_probe_cpl and pr_in is not None:
                            s_top_bt = s_top_bt + (ev_scale_val if use_dual_ground else 0.1) * pr_in
                        return _eval_top(s_top_bt.reshape(n_tok_so, surface_dim))

                    top_fn = jax.checkpoint(_top_shell_step) if use_remat else _top_shell_step
                    s_top_out = top_fn(tf_b, pr_b)  # [N_tok, D]

                    def _shell_outer_compute(x_kp1, xs_core):
                        st_k, rad_k, core_ev_k = xs_core[:3]
                        if mc_state_kn is not None:
                            s_k_in = st_k
                        else:
                            s_k_bt = st_k[:, None, :] + (0.1 * rad_k) * tf_b
                            if use_delib_probe_cpl and pr_b is not None and use_dual_ground:
                                s_k_bt = s_k_bt + core_ev_k * pr_b
                            s_k_in = s_k_bt.reshape(n_tok_so, surface_dim)
                        return _eval_shell_k(x_kp1, s_k_in, *xs_core[3:])

                    def _shell_outer_compute_src(x_kp1, xs_core):
                        s_k_out = _shell_outer_compute(x_kp1, xs_core)
                        return s_k_out, constrain_sharding(rms_norm(s_k_out, rad_norm_w_so), ("fsdp", None), mesh)

                    shell_nosrc_fn = jax.checkpoint(_shell_outer_compute) if use_remat else _shell_outer_compute
                    shell_src_fn = jax.checkpoint(_shell_outer_compute_src) if use_remat else _shell_outer_compute_src

                    # Keep sf_acc/sp_acc strictly OUTSIDE the jax.checkpoint boundary so the
                    # checkpointed shell body only retains x_kp1 (zero extra carry remat HBM).
                    sf_init_so = sf_shell_w_so[K_so - 1] * s_top_out.astype(jnp.float32)
                    sp_init_so = sp_shell_w_so[K_so - 1] * s_top_out.astype(jnp.float32) if use_shell_tap else jnp.zeros((), dtype=jnp.float32)

                    def _scan_nosrc_step(carry, xs):
                        x_kp1, sf_acc, sp_acc = carry
                        s_k_out = shell_nosrc_fn(x_kp1, xs[:-2])
                        return (s_k_out, sf_acc + xs[-2] * s_k_out.astype(jnp.float32), (sp_acc + xs[-1] * s_k_out.astype(jnp.float32)) if use_shell_tap else sp_acc), None

                    def _scan_src_step(carry, xs):
                        x_kp1, sf_acc, sp_acc = carry
                        s_k_out, h_rad_k = shell_src_fn(x_kp1, xs[:-2])
                        return (s_k_out, sf_acc + xs[-2] * s_k_out.astype(jnp.float32), (sp_acc + xs[-1] * s_k_out.astype(jnp.float32)) if use_shell_tap else sp_acc), h_rad_k

                    carry_so = (s_top_out, sf_init_so, sp_init_so)
                    if mc_state_kn is None:
                        if n_outer_nosrc_so > 0:
                            carry_so, _ = lax.scan(_scan_nosrc_step, carry_so, outer_scan_xs_so)
                        (c0_out_raw, sf_base_acc, sp_base_acc), h_src_rev = lax.scan(
                            _scan_src_step, carry_so, inner_scan_xs_so
                        )
                    else:
                        _xs_fin_so = (mc_state_kn[:-1][::-1], *shell_scan_xs_so[1:])
                        if n_outer_nosrc_so > 0:
                            carry_so, _ = lax.scan(_scan_nosrc_step, carry_so, tuple(x[:n_outer_nosrc_so] for x in _xs_fin_so))
                        (c0_out_raw, sf_base_acc, sp_base_acc), h_src_rev = lax.scan(
                            _scan_src_step, carry_so, tuple(x[n_outer_nosrc_so:] for x in _xs_fin_so)
                        )
                    # Keep h_src_rev in descending shell order (shell s -> index (k_src_keep_so - 1) - s)
                    # to eliminate the full [n_inner, N_tok, D] flip copy before tract gather/readout.
                    if _keep_top_src_so:
                        h_top_src = constrain_sharding(rms_norm(s_top_out, rad_norm_w_so), ("fsdp", None), mesh)
                        h_src_buf = constrain_sharding(
                            jnp.concatenate([h_top_src[None, :, :], h_src_rev], axis=0),
                            (None, "fsdp", None),
                            mesh,
                        )
                    else:
                        h_src_buf = constrain_sharding(h_src_rev, (None, "fsdp", None), mesh)

                    def _tracts_and_readout(h_src_kn, s_top_wk, c0_raw_in, sf_base_in, sp_base_in):
                        h_src_kn = constrain_sharding(h_src_kn, (None, "fsdp", None), mesh)
                        c0_base = c0_raw_in.astype(jnp.float32)
                        sf_base = sf_base_in
                        sp_base = sp_base_in

                        if use_fast_exit_so:
                            h_top_wk = (
                                h_src_kn[0]
                                if _keep_top_src_so
                                else rms_norm(s_top_wk, rad_norm_w_so)
                            )
                            p_easy_b, fast_logit_b = _compute_fast_exit_gate(
                                h_top_wk, params, config, dropout_key=fast_drop_key_so
                            )
                            fast_vec_b = _apply_fast_exit_axon(s_top_wk, h_top_wk, params)
                            axon_cond_so = (1.0 - p_easy_b).astype(target_dtype)  # [N_tok]
                        else:
                            p_easy_b = None
                            fast_logit_b = jnp.zeros((1,), dtype=jnp.float32)
                            fast_vec_b = None
                            axon_cond_so = None

                        if use_dyn_mot_so:
                            # Compute exact per-token source-shell router logits [N_tok, T] with ZERO [N_tok, K, T] buffer.
                            inv_sqrt_d = 1.0 / math.sqrt(float(surface_dim))
                            if _dyn_src_groups_so is not None:
                                logit_parts = [
                                    jnp.matmul(
                                        h_src_kn[_buf_idx],
                                        router_w_so_dt[_t_ids].T,
                                        preferred_element_type=jnp.float32,
                                    )
                                    for _buf_idx, _t_ids in _dyn_src_groups_so
                                ]
                                dyn_logits = jnp.concatenate(logit_parts, axis=-1)
                                if _dyn_inv_perm_so is not None:
                                    dyn_logits = dyn_logits[:, _dyn_inv_perm_so]
                                dyn_logits = dyn_logits * inv_sqrt_d
                            else:
                                src_mask_kt = (
                                    jnp.arange(k_src_keep_so - 1, -1, -1, dtype=jnp.int32)[:, None] == src_idx_so[None, :]
                                ).astype(jnp.float32)

                                def _score_shell_logits(acc_nt, inp_km):
                                    h_k_in, mask_t = inp_km
                                    sc_nt = jnp.matmul(
                                        h_k_in, router_w_so_dt.T, preferred_element_type=jnp.float32
                                    )
                                    return acc_nt + sc_nt * mask_t[None, :], None

                                dyn_logits, _ = lax.scan(
                                    _score_shell_logits,
                                    jnp.zeros((n_tok_so, t_total_so), dtype=jnp.float32),
                                    (h_src_kn, src_mask_kt),
                                )
                                dyn_logits = dyn_logits * inv_sqrt_d
                            raw_logits_bmt = params["core.shortcut_gate"].astype(jnp.float32)[None, :] + dyn_logits
                            tok_gates_so, tok_mask_so, soft_logits_bmt, m_blk_so = _route_dynamic_mot_simplex(
                                raw_logits_bmt, config, tf_drop_key, is_low_rank=is_low_rank_so
                            )
                            block_mot_bal = _compute_mot_balance_loss(soft_logits_bmt, tok_mask_so, config)
                            if m_blk_so < t_total_so:
                                _, blk_idx_so = lax.top_k(jnp.sum(tok_gates_so, axis=0), m_blk_so)
                                sel_src_so = src_idx_so[blk_idx_so]
                                sel_dst_so = dst_idx_so[blk_idx_so]
                                tr_tok_gates = jnp.swapaxes(tok_gates_so[:, blk_idx_so], 0, 1)  # [M, N_tok]
                                sel_tr_idx = blk_idx_so
                            else:
                                sel_src_so = src_idx_so
                                sel_dst_so = dst_idx_so
                                tr_tok_gates = jnp.swapaxes(tok_gates_so, 0, 1)  # [M, N_tok]
                                sel_tr_idx = None
                            h_src = h_src_kn[(k_src_keep_so - 1) - sel_src_so]  # [M, N_tok, D]
                            tr_dyn_scale = s_mix_so * tr_tok_gates.astype(target_dtype)
                            if axon_cond_so is not None:
                                tr_dyn_scale = tr_dyn_scale * axon_cond_so[None, :]
                            flux_raw = _contract_shortcut_tracts(h_src, params, sel_tr_idx, token_major=True)
                            w_c0_use = c0_shell_w_so[sel_dst_so]
                            w_sf_use = sf_shell_w_so[sel_dst_so]
                            w_sp_use = sp_shell_w_so[sel_dst_so]
                            w_ro_stack = jnp.stack([w_c0_use, w_sf_use, w_sp_use] if use_shell_tap else [w_c0_use, w_sf_use], axis=0)
                            eff_ro_mn = (w_ro_stack[:, :, None] * tr_dyn_scale[None, :, :].astype(jnp.float32)).astype(target_dtype)
                            ro_deltas = jnp.einsum("rmn,mnd->rnd", eff_ro_mn, flux_raw, preferred_element_type=jnp.float32)
                        else:
                            block_mot_bal = jnp.array(0.0, dtype=jnp.float32)
                            h_src = h_src_kn[(k_src_keep_so - 1) - tr_src_so]  # [M, N_tok, D] (already RMS-normalized)
                            flux_raw = _contract_shortcut_tracts(h_src, params, tr_idx_so, token_major=True)
                            w_ro_stack = jnp.stack([tr_w_c0_so, tr_w_sf_so, tr_w_sp_so] if use_shell_tap else [tr_w_c0_so, tr_w_sf_so], axis=0)
                            eff_ro_m = w_ro_stack * tr_scale_so[None, :].astype(jnp.float32)
                            if axon_cond_so is not None:
                                eff_ro_mn = (eff_ro_m[:, :, None] * axon_cond_so[None, None, :].astype(jnp.float32)).astype(target_dtype)
                                ro_deltas = jnp.einsum("rmn,mnd->rnd", eff_ro_mn, flux_raw, preferred_element_type=jnp.float32)
                            else:
                                ro_deltas = jnp.einsum("rm,mnd->rnd", eff_ro_m.astype(target_dtype), flux_raw, preferred_element_type=jnp.float32)

                        c0_f32 = c0_base + ro_deltas[0]
                        sf_f32 = sf_base + ro_deltas[1]
                        sp_pre_f32 = (sp_base + ro_deltas[2]) if use_shell_tap else sp_base
                        if p_easy_b is not None and fast_vec_b is not None:
                            p_w = p_easy_b[..., None]
                            deep_w = 1.0 - p_w
                            fast_f32 = fast_vec_b.astype(jnp.float32)
                            c0_f32 = deep_w * c0_f32 + p_w * fast_f32
                            sf_f32 = deep_w * sf_f32 + p_w * fast_f32
                            if use_shell_tap:
                                sp_pre_f32 = deep_w * sp_pre_f32 + p_w * fast_f32

                        c0_dt = c0_f32.astype(target_dtype)
                        c0_out_n = transform_spectral_core_jax(c0_dt, params, config) if use_cent_readout else c0_dt
                        sf_out_n = sf_f32.astype(target_dtype)
                        sp_out_n = (
                            _project_shell_pool(
                                sp_pre_f32.astype(target_dtype),
                                w_shell_t,
                                w_shell_scaled,
                                shell_scale_raw_dt,
                                use_balanced_shell_ro,
                            )
                            if use_shell_tap
                            else jnp.zeros_like(c0_dt)
                        )
                        c0_out = c0_out_n.reshape(B, tb_so, surface_dim)
                        sf_out = sf_out_n.reshape(B, tb_so, surface_dim)
                        sp_out = sp_out_n.reshape(B, tb_so, surface_dim)
                        fast_logit_b = fast_logit_b.reshape(B, tb_so) if use_fast_exit_so else fast_logit_b
                        return (
                            constrain_sharding(c0_out, ("fsdp", None, None), mesh),
                            constrain_sharding(sf_out, ("fsdp", None, None), mesh),
                            constrain_sharding(sp_out, ("fsdp", None, None), mesh),
                            block_mot_bal,
                            constrain_sharding(fast_logit_b, ("fsdp", None), mesh) if use_fast_exit_so else fast_logit_b,
                        )

                    readout_fn = jax.checkpoint(_tracts_and_readout) if use_remat else _tracts_and_readout
                    return readout_fn(h_src_buf, s_top_out, c0_out_raw, sf_base_acc, sp_base_acc)

                shell_dim_prod = int(num_shells) * int(surface_dim)
                if use_remat:
                    if shell_dim_prod >= 96000:
                        shell_outer_max_bt = 1024
                    elif shell_dim_prod >= 52000:
                        shell_outer_max_bt = 2048
                    elif shell_dim_prod >= 24000:
                        shell_outer_max_bt = 4096
                    elif shell_dim_prod >= 18000:
                        shell_outer_max_bt = 8192
                    else:
                        shell_outer_max_bt = 16384
                else:
                    if shell_dim_prod >= 96000:
                        shell_outer_max_bt = 512
                    elif shell_dim_prod >= 52000:
                        shell_outer_max_bt = 1024
                    elif shell_dim_prod >= 24000:
                        shell_outer_max_bt = 2048
                    elif shell_dim_prod >= 20000:
                        shell_outer_max_bt = 4096
                    else:
                        shell_outer_max_bt = 8192
                if n_delib_so > 1:
                    shell_outer_max_bt = min(shell_outer_max_bt, 512 if shell_dim_prod >= 96000 else (1024 if shell_dim_prod >= 52000 else (2048 if shell_dim_prod >= 24000 else 4096)))
                if jnp.dtype(target_dtype).itemsize >= 4:
                    shell_outer_max_bt = max(256, shell_outer_max_bt // 2)
                max_t_blk = max(1, shell_outer_max_bt // local_b)
                if T <= max_t_blk:
                    t_blk = T
                else:
                    t_blk = next(
                        (c for c in (2048, 1024, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1) if c <= max_t_blk and T % c == 0),
                        1,
                    )

                if t_blk == T:
                    eff_core_all, surface_all, shell_pool_all, mot_balance_loss, fl_single = _run_shell_outer_block(tf_seq_dt, probe_seq)
                    if use_fast_exit_so:
                        fast_exit_logits_all = constrain_sharding(fl_single, ("fsdp", None), mesh)
                else:
                    n_blk = T // t_blk
                    tf_blocks = jnp.swapaxes(tf_seq_dt.reshape(B, n_blk, t_blk, surface_dim), 0, 1)
                    if probe_seq is not None:
                        pr_blocks = jnp.swapaxes(probe_seq.reshape(B, n_blk, t_blk, surface_dim), 0, 1)
                        _, (ec_chunks, sf_chunks, sp_chunks, mb_chunks, fl_chunks) = lax.scan(
                            lambda _, inp: (None, _run_shell_outer_block(inp[0], inp[1])),
                            None,
                            (tf_blocks, pr_blocks),
                        )
                    else:
                        _, (ec_chunks, sf_chunks, sp_chunks, mb_chunks, fl_chunks) = lax.scan(
                            lambda _, tf_b: (None, _run_shell_outer_block(tf_b, None)),
                            None,
                            tf_blocks,
                        )
                    mot_balance_loss = jnp.mean(mb_chunks)
                    if use_fast_exit_so:
                        fast_exit_logits_all = constrain_sharding(
                            jnp.swapaxes(fl_chunks, 0, 1).reshape(B, T), ("fsdp", None), mesh
                        )
                    eff_core_all = constrain_sharding(
                        jnp.swapaxes(ec_chunks, 0, 1).reshape(B, T, surface_dim), ("fsdp", None, None), mesh
                    )
                    surface_all = constrain_sharding(
                        jnp.swapaxes(sf_chunks, 0, 1).reshape(B, T, surface_dim), ("fsdp", None, None), mesh
                    )
                    shell_pool_all = constrain_sharding(
                        jnp.swapaxes(sp_chunks, 0, 1).reshape(B, T, surface_dim), ("fsdp", None, None), mesh
                    )
            else:
                def _couple_step(tf_c, pr_c):
                    # tf_c: [B, tc, D] sharded ("fsdp", None, None)
                    tc = tf_c.shape[1]
                    coupled_4d = state[:, None, :, :] + (0.1 * tf_c[:, :, None, :] * rad_prof[None, :, :, :])
                    coupled = constrain_sharding(
                        coupled_4d.reshape(B * tc, num_shells, surface_dim),
                        ("fsdp", None, None),
                        mesh,
                    )
                    if use_delib_probe_cpl and pr_c is not None:
                        pr_flat_c = constrain_sharding(pr_c.reshape(B * tc, surface_dim), ("fsdp", None), mesh)
                        if use_dual_ground:
                            c_core = coupled[:, :1, :] + beta_core_val * ev_scale_val * pr_flat_c[:, None, :]
                            c_mantle = coupled[:, -1:, :] + ev_scale_val * pr_flat_c[:, None, :]
                            coupled = (
                                jnp.concatenate([c_core, coupled[:, 1:-1, :], c_mantle], axis=1)
                                if num_shells > 2
                                else jnp.concatenate([c_core, c_mantle], axis=1)
                            )
                        else:
                            c_mantle = coupled[:, -1:, :] + 0.1 * pr_flat_c[:, None, :]
                            coupled = jnp.concatenate([coupled[:, :-1, :], c_mantle], axis=1)
                    # Outer _couple_step is already checkpointed via couple_fn when use_remat=True;
                    # pass use_remat=False here to avoid nested double-rematerialization during backprop.
                    if use_remat and _n_delib_cpl > 1:
                        tf_drop_key_c = jax.random.fold_in(shortcut_dropout_key, 2) if shortcut_dropout_key is not None else None
                        st_out = _per_token_delib_cycles_jax(
                            params, coupled, buffers, config=config, mesh=mesh,
                            use_remat=True, shortcut_dropout_key=tf_drop_key_c,
                            allow_fast_exit_skip=False, is_training=(targets is not None),
                        )
                    elif shortcut_dropout_key is not None:
                        tf_drop_key_c = jax.random.fold_in(shortcut_dropout_key, 2)
                        st_out = _per_token_delib_cycles_jax(
                            params, coupled, buffers, config=config, mesh=mesh,
                            use_remat=False, shortcut_dropout_key=tf_drop_key_c,
                            allow_fast_exit_skip=False, is_training=(targets is not None),
                        )
                    else:
                        st_out = _per_token_delib_cycles_jax(
                            params, coupled, buffers, config=config, mesh=mesh,
                            use_remat=False, allow_fast_exit_skip=False,
                            is_training=(targets is not None),
                        )
                    c0 = transform_spectral_core_jax(st_out[:, 0, :], params, config) if use_cent_readout else st_out[:, 0, :]
                    sf = _extract_surface_readout_jax(
                        st_out, config=config, encephalization_alpha=encephalization_alpha, shell_score=params.get("motor.shell_score")
                    )
                    if use_shell_tap:
                        sp_pre = jnp.sum(shell_weights[None, :, None] * st_out, axis=1)
                        sp = _project_shell_pool(sp_pre, w_shell_t, w_shell_scaled, shell_scale_raw_dt, use_balanced_shell_ro)
                    else:
                        sp = jnp.zeros((st_out.shape[0], surface_dim), dtype=target_dtype)
                    return (
                        constrain_sharding(c0.reshape(B, tc, surface_dim), ("fsdp", None, None), mesh),
                        constrain_sharding(sf.reshape(B, tc, surface_dim), ("fsdp", None, None), mesh),
                        constrain_sharding(sp.reshape(B, tc, surface_dim), ("fsdp", None, None), mesh),
                    )

                couple_fn = jax.checkpoint(_couple_step) if (use_remat and _n_delib_cpl <= 1) else _couple_step
                if t_chunk == T:
                    eff_core_all, surface_all, shell_pool_all = couple_fn(tf_seq_dt, probe_seq)
                else:
                    n_c = T // t_chunk
                    tf_chunks = jnp.swapaxes(tf_seq_dt.reshape(B, n_c, t_chunk, surface_dim), 0, 1)  # [n_c, B, t_chunk, D]
                    if probe_seq is not None:
                        pr_chunks = jnp.swapaxes(probe_seq.reshape(B, n_c, t_chunk, surface_dim), 0, 1)
                        _, (ec_chunks, sf_chunks, sp_chunks) = lax.scan(
                            lambda _, inp: (None, couple_fn(inp[0], inp[1])),
                            None,
                            (tf_chunks, pr_chunks),
                        )
                    else:
                        _, (ec_chunks, sf_chunks, sp_chunks) = lax.scan(
                            lambda _, tf_c: (None, couple_fn(tf_c, None)),
                            None,
                            tf_chunks,
                        )
                    eff_core_all = constrain_sharding(
                        jnp.swapaxes(ec_chunks, 0, 1).reshape(B, T, surface_dim), ("fsdp", None, None), mesh
                    )
                    surface_all = constrain_sharding(
                        jnp.swapaxes(sf_chunks, 0, 1).reshape(B, T, surface_dim), ("fsdp", None, None), mesh
                    )
                    shell_pool_all = constrain_sharding(
                        jnp.swapaxes(sp_chunks, 0, 1).reshape(B, T, surface_dim), ("fsdp", None, None), mesh
                    )

            init_core = eff_core_all[:, 0, :]
            eff_core = init_core
            if use_cent_readout:
                query_surface_all = eff_core_all + p_scaled_all[None, :, :] + tf_flux.astype(target_dtype)
                motor_surface_all = jnp.zeros_like(query_surface_all)
            else:
                motor_surface_all = surface_all + p_scaled_all[None, :, :]
                query_surface_all = motor_surface_all + tf_flux.astype(target_dtype)
        else:
            surface = _extract_surface_readout_jax(
                state, config=config, encephalization_alpha=encephalization_alpha, shell_score=params.get("motor.shell_score")
            )
            init_core = state[:, 0, :]
            eff_core = transform_spectral_core_jax(init_core, params, config) if use_cent_readout else init_core
            eff_core_all = jnp.broadcast_to(eff_core[:, None, :], (B, T, surface_dim))
            shell_pool_all = None
            if use_cent_readout:
                core_t = eff_core[:, None, :] + p_scaled_all[None, :, :]
                query_surface_all = core_t + tf_flux.astype(target_dtype)
                motor_surface_all = jnp.zeros_like(query_surface_all)
            else:
                motor_surface_all = surface[:, None, :] + p_scaled_all[None, :, :]
                query_surface_all = motor_surface_all + tf_flux.astype(target_dtype)

        # 2. Query-Chunked Multi-Head Arcuate Cross-Resonance (hoist RoPE keys outside remat boundary)

        def _parallel_cross_resonance(ms_all):
            q_all = jnp.matmul(ms_all, params["motor.q_proj.weight"].T).reshape(B, T, num_heads, head_dim)
            q_all = jnp.swapaxes(q_all, 1, 2)  # [B, H, T, head_dim]
            if config is not None and config.use_rope:
                q_all = apply_rope(q_all, total_prompt_L + jnp.arange(T, dtype=jnp.int32), theta=config.rope_theta)
            res_heads = _chunked_mha_jax(
                q_all,
                dpa_keys,
                dpa_values,
                attn_mask=dpa_valid,
                is_causal=True,
                query_pos_offset=dpa_q_offset,
                top_k_res=top_k_res,
                chunk_size=512,
                use_remat=use_remat,
                mesh=mesh,
            )
            return rms_norm(
                jnp.matmul(res_heads, params["motor.out_proj.weight"].T),
                params["motor.resonance_norm.weight"],
            )

        # Single-level remat lives inside _chunked_mha_jax's 512-token chunk scan
        # (zero nested double-remat, 4x lower peak attention HBM during backprop).
        resonance_all = _parallel_cross_resonance(query_surface_all)  # [B, T, D]

        # 3. Dynamic concentric shell pooling & vectorized depth-decayed efference recurrence setup
        if num_shells > 1:
            gamma_0 = 0.15
            gamma_end = 0.02
            decay_rate = math.exp(math.log(gamma_end / gamma_0) / float(max(num_shells - 2, 1)))
            gamma_vals = [gamma_0 * (decay_rate ** k) for k in range(num_shells - 1)] + [0.0]
            if num_shells > 16:
                gamma_vals[15] = 0.0
            gammas = jnp.array(gamma_vals, dtype=jnp.float32)[None, :, None].astype(target_dtype)
        else:
            gammas = jnp.array([[[0.15]]], dtype=target_dtype)

        ig = jnp.clip(params.get("motor.input_gate", jnp.ones(5, dtype=jnp.float32)), -5.0, 5.0).astype(target_dtype)
        gated_ms_seq = jnp.swapaxes(ig[0] * motor_surface_all, 0, 1)  # [T, B, D]
        gated_res_seq = jnp.swapaxes(ig[2] * resonance_all, 0, 1)     # [T, B, D]

        fused_norm_w = params["motor.fused_norm.weight"]
        fc_gate_w = params["motor.swiglu.fc_gate.weight"]
        fc_val_w = params["motor.swiglu.fc_val.weight"]
        fc_down_w = params["motor.swiglu.fc_down.weight"]
        norm_mid_w = params["motor.norm_mid.weight"]
        plan_gate_w_t = params["motor.plan_gate.weight"].T
        plan_gate_b = params["motor.plan_gate.bias"].astype(target_dtype)
        plan_decay = jnp.clip(params["motor.plan_decay"].astype(jnp.float32), 0.0, 0.92).astype(target_dtype)
        plan_write = params["motor.plan_write"].astype(target_dtype)
        plan_update_w_t = params["motor.plan_update.weight"].T
        eff_proj_w = params.get("motor.efference_proj.weight")
        eff_gate_w = params.get("core.efference_gate.weight")
        eff_proj_t = eff_proj_w.T if eff_proj_w is not None else None
        eff_gate_t = eff_gate_w.T if eff_gate_w is not None else None
        radial_norm_w = params["core.radial_norm.weight"]
        use_plan = getattr(config, "use_plan", True)
        use_swiglu_motor = getattr(config, "use_swiglu", True)
        use_per_tok_eff = bool(getattr(config, "use_per_token_efference", False)) and (eff_proj_t is not None) and (eff_gate_t is not None)

        def _tf_motor_step(carry, xs):
            cur_state, cur_plan, prev_h = carry
            ms_t, res_t, p_scaled_t = xs

            cur_core = cur_state[:, 0, :]
            if use_shell_tap:
                shell_proj = jnp.matmul(cur_state, w_shell_scaled)
                shell_pool = jnp.sum(shell_weights[None, :, None] * shell_proj, axis=1)
            else:
                shell_pool = jnp.zeros((B, surface_dim), dtype=target_dtype)

            ms_blended = jnp.where(
                samp_p_f32 < 1.0 - 1e-4,
                samp_p_dt * ms_t + one_minus_p_dt * (ms_t + ig[0] * prev_h),
                ms_t,
            ) if use_self_feed_tf else ms_t
            fused_in = jnp.concatenate([
                ms_blended,
                ig[1] * cur_core,
                res_t,
                ig[3] * shell_pool,
                ig[4] * (cur_plan if use_plan else jnp.zeros_like(cur_plan)),
            ], axis=-1)
            fused = rms_norm(fused_in, fused_norm_w)
            h = rms_norm(swiglu(fused, fc_gate_w, fc_val_w, fc_down_w, use_swiglu=use_swiglu_motor), norm_mid_w)

            if use_plan:
                phase_batch = jnp.broadcast_to(p_scaled_t[None, :], (B, surface_dim))
                plan_input = jnp.concatenate([h, phase_batch], axis=-1)
                p_gate = jax.nn.sigmoid(jnp.matmul(plan_input, plan_gate_w_t) + plan_gate_b)
                plan_update = jnp.matmul(plan_input, plan_update_w_t)
                nxt_plan = jnp.clip(plan_decay * cur_plan + plan_write * p_gate * plan_update, -50.0, 50.0).astype(target_dtype)
            else:
                nxt_plan = cur_plan

            if use_per_tok_eff:
                efference = jnp.matmul(h, eff_proj_t)
                eff_projected = jnp.matmul(jax.nn.silu(efference), eff_gate_t)
                eff_normed = rms_norm(eff_projected, radial_norm_w).astype(target_dtype)

                if num_shells > 1:
                    nxt_state = ((1.0 - gammas) * cur_state + gammas * eff_normed[:, None, :]).astype(target_dtype)
                else:
                    nxt_core = (0.85 * cur_core + 0.15 * eff_normed).astype(target_dtype)
                    nxt_state = cur_state.at[:, 0, :].set(nxt_core)
            else:
                nxt_state = cur_state

            return (nxt_state, nxt_plan, lax.stop_gradient(h)), h

        if use_par_plan:
            # Parallel associative scan over T tokens (log2(T) depth instead of T-step sequential scan)
            if shell_pool_all is None:
                if use_shell_tap:
                    sp_static_pre = jnp.sum(shell_weights[None, :, None] * state, axis=1)
                    sp_static = _project_shell_pool(sp_static_pre, w_shell_t, w_shell_scaled, shell_scale_raw_dt, use_balanced_shell_ro)
                    sp_all = jnp.broadcast_to(sp_static[:, None, :], (B, T, surface_dim))
                else:
                    sp_all = jnp.zeros((B, T, surface_dim), dtype=target_dtype)
            else:
                sp_all = shell_pool_all

            _mp_motor = get_mesh_axis_sizes(mesh)[1] if mesh is not None else 1
            _fuse_motor_gv = _mp_motor <= 1

            def _par_plan_motor(ms_all, ec_all, res_all, sp_in, init_plan):
                fused_par = jnp.concatenate([
                    ig[0] * ms_all,
                    ig[1] * ec_all,
                    ig[2] * res_all,
                    ig[3] * sp_in,
                    jnp.zeros((B, T, surface_dim), dtype=target_dtype),
                ], axis=-1)
                h_pre = rms_norm(
                    swiglu(
                        rms_norm(fused_par, fused_norm_w),
                        fc_gate_w,
                        fc_val_w,
                        fc_down_w,
                        use_swiglu=use_swiglu_motor,
                        fuse_gv=_fuse_motor_gv,
                    ),
                    norm_mid_w,
                )
                if use_plan:
                    phase_bt = jnp.broadcast_to(p_scaled_all[None, :, :], (B, T, surface_dim))
                    plan_in = jnp.concatenate([h_pre, phase_bt], axis=-1)
                    if _fuse_motor_gv:
                        plan_gv_w_t = jnp.concatenate([plan_gate_w_t, plan_update_w_t], axis=-1)
                        p_gate_raw, p_upd = jnp.split(jnp.matmul(plan_in, plan_gv_w_t), 2, axis=-1)
                        p_gate = jax.nn.sigmoid(p_gate_raw + plan_gate_b)
                    else:
                        p_gate = jax.nn.sigmoid(jnp.matmul(plan_in, plan_gate_w_t) + plan_gate_b)
                        p_upd = jnp.matmul(plan_in, plan_update_w_t)
                    b_seq = (plan_write * p_gate * p_upd).astype(jnp.float32)
                    a_seq = jnp.broadcast_to(plan_decay.astype(jnp.float32), b_seq.shape)
                    # Fold plan_decay * init_plan into step 0 so associative_scan preserves persona/initial plan across all steps
                    b_seq = b_seq.at[:, 0, :].add(plan_decay.astype(jnp.float32) * init_plan.astype(jnp.float32))

                    def _assoc_op(left, right):
                        a1, b1 = left
                        a2, b2 = right
                        return a2 * a1, a2 * b1 + b2

                    _, plan_out = lax.associative_scan(_assoc_op, (a_seq, b_seq), axis=1)
                    plan_prev = jnp.concatenate([init_plan[:, None, :].astype(jnp.float32), plan_out[:, :-1, :]], axis=1)
                    plan_prev = jnp.clip(plan_prev, -50.0, 50.0).astype(target_dtype)
                    h_comb = h_pre + ig[4] * plan_prev
                    if use_self_feed_tf and T > 1:
                        h_self_prev = jnp.concatenate(
                            [jnp.zeros((B, 1, surface_dim), dtype=target_dtype), lax.stop_gradient(h_pre[:, :-1, :])],
                            axis=1,
                        )
                        h_comb = jnp.where(
                            samp_p_f32 < 1.0 - 1e-4,
                            samp_p_dt * h_comb + one_minus_p_dt * (h_comb + ig[0] * h_self_prev),
                            h_comb,
                        )
                    return jnp.swapaxes(rms_norm(h_comb, norm_mid_w), 0, 1)
                if use_self_feed_tf and T > 1:
                    h_self_prev = jnp.concatenate(
                        [jnp.zeros((B, 1, surface_dim), dtype=target_dtype), lax.stop_gradient(h_pre[:, :-1, :])],
                        axis=1,
                    )
                    h_blended = jnp.where(
                        samp_p_f32 < 1.0 - 1e-4,
                        samp_p_dt * h_pre + one_minus_p_dt * (h_pre + ig[0] * h_self_prev),
                        h_pre,
                    )
                    h_pre = rms_norm(h_blended, norm_mid_w)
                return jnp.swapaxes(h_pre, 0, 1)

            par_motor_fn = jax.checkpoint(_par_plan_motor) if use_remat else _par_plan_motor
            h_seq = par_motor_fn(motor_surface_all, eff_core_all, resonance_all, sp_all, init_plan)
        elif use_core_coupling and (not getattr(config, "use_per_token_efference", False)):
            gated_core_seq = jnp.swapaxes(ig[1] * eff_core_all, 0, 1)
            gated_sp_seq = jnp.swapaxes(
                ig[3] * (shell_pool_all if shell_pool_all is not None else jnp.zeros((B, T, surface_dim), dtype=target_dtype)),
                0, 1,
            )

            def _tf_coupled_step(carry, xs):
                cur_plan, prev_h = carry
                ms_t, core_t, res_t, sp_t, p_scaled_t = xs
                ms_blended = jnp.where(
                    samp_p_f32 < 1.0 - 1e-4,
                    samp_p_dt * ms_t + one_minus_p_dt * (ms_t + ig[0] * prev_h),
                    ms_t,
                ) if use_self_feed_tf else ms_t
                fused_in = jnp.concatenate([
                    ms_blended,
                    core_t,
                    res_t,
                    sp_t,
                    ig[4] * (cur_plan if use_plan else jnp.zeros_like(cur_plan)),
                ], axis=-1)
                fused = rms_norm(fused_in, fused_norm_w)
                h = rms_norm(swiglu(fused, fc_gate_w, fc_val_w, fc_down_w, use_swiglu=use_swiglu_motor), norm_mid_w)
                if use_plan:
                    phase_batch = jnp.broadcast_to(p_scaled_t[None, :], (B, surface_dim))
                    plan_input = jnp.concatenate([h, phase_batch], axis=-1)
                    p_gate = jax.nn.sigmoid(jnp.matmul(plan_input, plan_gate_w_t) + plan_gate_b)
                    plan_update = jnp.matmul(plan_input, plan_update_w_t)
                    nxt_plan = jnp.clip(plan_decay * cur_plan + plan_write * p_gate * plan_update, -50.0, 50.0).astype(target_dtype)
                else:
                    nxt_plan = cur_plan
                return (nxt_plan, lax.stop_gradient(h)), h

            c_scan_fn = jax.checkpoint(_tf_coupled_step) if use_remat else _tf_coupled_step
            _, h_seq = lax.scan(
                c_scan_fn,
                (init_plan, jnp.zeros((B, surface_dim), dtype=target_dtype)),
                (gated_ms_seq, gated_core_seq, gated_res_seq, gated_sp_seq, p_scaled_all),
            )
        else:
            motor_scan_fn = jax.checkpoint(_tf_motor_step) if use_remat else _tf_motor_step
            motor_init_state = state.at[:, 0, :].set(eff_core) if use_cent_readout else state
            _, h_seq = lax.scan(
                motor_scan_fn,
                (motor_init_state, init_plan, jnp.zeros((B, surface_dim), dtype=target_dtype)),
                (gated_ms_seq, gated_res_seq, p_scaled_all),
            )

        # 4. Chunked Systolic Vocabulary Projection & Cross-Entropy Outside Sequential Scan
        temp = jnp.clip(params["motor.temperature_scale"].astype(jnp.float32), 0.1, 5.0).astype(target_dtype)
        affine = params["motor.affine_scale"][None, None, :].astype(target_dtype)
        active_affine = per_token_affine if per_token_affine is not None else affine
        h_scaled_btd = constrain_sharding(
            (jnp.swapaxes(h_seq, 0, 1) * active_affine) / temp,
            ("fsdp", None, None),
            mesh,
        )
        targets_bt = constrain_sharding(targets[:, :T], ("fsdp", None), mesh)
        w_emb_t = params.get("motor.head.weight", params["sensory.embedding.weight"]).T

        fsdp_ways_ce = int(mesh.shape.get("fsdp", 1)) if (mesh is not None and hasattr(mesh, "shape")) else 1
        local_b_ce = max(1, B // max(1, fsdp_ways_ce))
        max_chunk_t = max(1, 4096 // local_b_ce)
        chunk_t = T if T <= max_chunk_t else next(
            (c for c in (1024, 768, 512, 384, 256, 192, 128, 96, 64, 48, 32, 16, 8, 4, 2, 1) if c <= max_chunk_t and T % c == 0),
            1,
        )
        num_chunks = T // chunk_t
        weights_bt = (
            constrain_sharding(target_weights[:, :T].astype(jnp.float32), ("fsdp", None), mesh)
            if target_weights is not None
            else jnp.ones((B, T), dtype=jnp.float32)
        )

        fast_exit_w = float(getattr(config, "shortcut_fast_exit_loss_weight", 0.05)) if config is not None else 0.0
        use_fast_exit_ce = (fast_exit_logits_all is not None) and (fast_exit_w > 0.0)
        fast_ce_pivot = float(getattr(config, "shortcut_fast_exit_ce_pivot", 1.5)) if config is not None else 1.5

        def _ce_loss_chunk(h_c, t_c, w_c, fl_c=None):
            h_c = constrain_sharding(h_c, ("fsdp", None, None), mesh)
            t_c = constrain_sharding(t_c, ("fsdp", None), mesh)
            w_c = constrain_sharding(w_c, ("fsdp", None), mesh)
            logits_c = constrain_sharding(jnp.matmul(h_c, w_emb_t).astype(jnp.float32), ("fsdp", None, "mp"), mesh)
            safe_t = jnp.maximum(t_c, 0)
            tgt_logits = jnp.take_along_axis(logits_c, safe_t[..., None], axis=-1).squeeze(-1)
            lse = jax.nn.logsumexp(logits_c, axis=-1)
            ce_c = lse - tgt_logits
            mask_c = (t_c >= 0).astype(jnp.float32)
            eff_w = mask_c * w_c
            loss_c, _ = _compute_token_ce_and_z_loss(ce_c, lse, mask_c, eff_w, config)
            if fl_c is not None:
                fl_c = constrain_sharding(fl_c.astype(jnp.float32), ("fsdp", None), mesh)
                # Detached token-difficulty calibration: easy tokens (CE < pivot) unlock fast-exit, hard tokens stay deep.
                y_easy_c = lax.stop_gradient(jax.nn.sigmoid((fast_ce_pivot - ce_c) / 0.75))
                fast_bce_c = jnp.maximum(fl_c, 0.0) - fl_c * y_easy_c + jnp.log1p(jnp.exp(-jnp.abs(fl_c)))
                fast_bce_sum_c = jnp.sum(fast_bce_c * eff_w)
                fast_prob_sum_c = jnp.sum(jax.nn.sigmoid(fl_c) * eff_w)
            else:
                fast_bce_sum_c = jnp.array(0.0, dtype=jnp.float32)
                fast_prob_sum_c = jnp.array(0.0, dtype=jnp.float32)
            return (
                jnp.sum(loss_c),
                jnp.sum(eff_w),
                jnp.sum(ce_c * eff_w),
                jnp.sum(ce_c * eff_w, axis=-1),
                jnp.sum(eff_w, axis=-1),
                fast_bce_sum_c,
                fast_prob_sum_c,
            )

        if num_chunks == 1:
            loss_sum, mask_sum, raw_ce_sum, sample_ce_num, sample_ce_den, fast_bce_sum, fast_prob_sum = _ce_loss_chunk(
                h_scaled_btd, targets_bt, weights_bt, fast_exit_logits_all if use_fast_exit_ce else None
            )
        else:
            h_chunks = jnp.swapaxes(h_scaled_btd.reshape(B, num_chunks, chunk_t, surface_dim), 0, 1)
            t_chunks = jnp.swapaxes(targets_bt.reshape(B, num_chunks, chunk_t), 0, 1)
            w_chunks = jnp.swapaxes(weights_bt.reshape(B, num_chunks, chunk_t), 0, 1)
            if use_fast_exit_ce:
                fl_ce_chunks = jnp.swapaxes(fast_exit_logits_all.reshape(B, num_chunks, chunk_t), 0, 1)
                ce_fn = lambda _, inp: (None, _ce_loss_chunk(inp[0], inp[1], inp[2], inp[3]))
                ce_scan = jax.checkpoint(ce_fn) if (use_remat or num_chunks > 2) else ce_fn
                _, (chunk_losses, chunk_masks, chunk_raw_ces, chunk_s_ce, chunk_s_w, chunk_fbce, chunk_fprob) = lax.scan(
                    ce_scan, None, (h_chunks, t_chunks, w_chunks, fl_ce_chunks)
                )
            else:
                ce_fn = lambda _, inp: (None, _ce_loss_chunk(inp[0], inp[1], inp[2], None))
                ce_scan = jax.checkpoint(ce_fn) if (use_remat or num_chunks > 2) else ce_fn
                _, (chunk_losses, chunk_masks, chunk_raw_ces, chunk_s_ce, chunk_s_w, chunk_fbce, chunk_fprob) = lax.scan(
                    ce_scan, None, (h_chunks, t_chunks, w_chunks)
                )
            loss_sum = jnp.sum(chunk_losses)
            mask_sum = jnp.sum(chunk_masks)
            raw_ce_sum = jnp.sum(chunk_raw_ces)
            sample_ce_num = jnp.sum(chunk_s_ce, axis=0)
            sample_ce_den = jnp.sum(chunk_s_w, axis=0)
            fast_bce_sum = jnp.sum(chunk_fbce)
            fast_prob_sum = jnp.sum(chunk_fprob)

        mask_denom = jnp.maximum(mask_sum, 1.0)
        opt_loss = loss_sum / mask_denom
        opt_loss = opt_loss + _compute_shell_balance_loss(params, config) + mot_balance_loss
        if use_fast_exit_ce:
            fast_max_rate = float(getattr(config, "shortcut_fast_exit_max_rate", 0.50))
            mean_p_easy = fast_prob_sum / mask_denom
            rate_excess = jnp.maximum(0.0, mean_p_easy - fast_max_rate)
            opt_loss = opt_loss + jnp.asarray(fast_exit_w, dtype=jnp.float32) * (
                (fast_bce_sum / mask_denom) + 4.0 * rate_excess * rate_excess
            )
        raw_ce = raw_ce_sum / mask_denom
        base_loss = opt_loss + lax.stop_gradient(raw_ce - opt_loss)
        if ponder_cost is not None and (getattr(config, "use_adaptive_thinking", False) or getattr(config, "use_confidence_thinking", False)):
            base_loss = base_loss + float(getattr(config, "thinking_cost_weight", 0.001)) * ponder_cost
        if delib_halt_logits is not None and getattr(config, "use_confidence_thinking", False):
            conf_w = float(getattr(config, "thinking_confidence_loss_weight", 0.15))
            if conf_w > 0.0:
                per_sample_ce = sample_ce_num / jnp.maximum(sample_ce_den, 1.0)
                conf_loss = _compute_calibrated_thinking_confidence_loss(delib_halt_logits, per_sample_ce, targets_bt, config)
                base_loss = base_loss + conf_w * conf_loss

        # Multi-Token Prediction (MTP) auxiliary cross-entropy (chunked along T preserving FSDP axis 0)
        if getattr(config, "num_mtp_heads", 1) > 1:
            mtp_loss_sum = 0.0
            h_btd = constrain_sharding(jnp.swapaxes(h_seq, 0, 1), ("fsdp", None, None), mesh)  # [B, T, D]
            h_prev = h_btd
            w_tok_emb = params.get("sensory.embedding.weight")
            for m in range(1, config.num_mtp_heads):
                if T > m and f"motor.mtp.{m}.fc_gate.weight" in params:
                    Tm = T - m
                    tok_prefix = targets[:, m - 1 : T - 1]
                    emb_prefix = w_tok_emb[jnp.maximum(tok_prefix, 0)]  # [B, Tm, D]
                    h_m_in = jnp.concatenate([h_prev[:, :Tm, :], emb_prefix], axis=-1)
                    gate_m = jax.nn.silu(jnp.matmul(h_m_in, params[f"motor.mtp.{m}.fc_gate.weight"].T))
                    val_m = jnp.matmul(h_m_in, params[f"motor.mtp.{m}.fc_val.weight"].T)
                    down_m = jnp.matmul(gate_m * val_m, params[f"motor.mtp.{m}.fc_down.weight"].T)
                    h_m = constrain_sharding(
                        rms_norm(h_prev[:, :Tm, :] + down_m, params[f"motor.mtp.{m}.norm.weight"]),
                        ("fsdp", None, None),
                        mesh,
                    )
                    scale_m = params[f"motor.mtp.{m}.affine_scale"][None, None, :].astype(target_dtype)
                    h_m_scaled = (h_m * scale_m) / temp
                    tgt_m = constrain_sharding(targets[:, m:T], ("fsdp", None), mesh)
                    w_m_all = (
                        constrain_sharding(target_weights[:, m:T].astype(jnp.float32), ("fsdp", None), mesh)
                        if target_weights is not None
                        else jnp.ones((B, Tm), dtype=jnp.float32)
                    )
                    mtp_chunk_t = Tm if Tm <= max_chunk_t else next(
                        (c for c in (4096, 3072, 2048, 1536, 1024, 768, 512, 384, 256, 192, 128, 96, 64, 48, 32, 16, 8, 4, 2, 1) if c <= max_chunk_t and Tm % c == 0),
                        1,
                    )
                    mtp_n_chunks = Tm // mtp_chunk_t

                    def _mtp_ce_chunk(hc, tc, wc):
                        hc = constrain_sharding(hc, ("fsdp", None, None), mesh)
                        tc = constrain_sharding(tc, ("fsdp", None), mesh)
                        wc = constrain_sharding(wc, ("fsdp", None), mesh)
                        lg_c = constrain_sharding(jnp.matmul(hc, w_emb_t).astype(jnp.float32), ("fsdp", None, "mp"), mesh)
                        st_c = jnp.maximum(tc, 0)
                        tl_c = jnp.take_along_axis(lg_c, st_c[..., None], axis=-1).squeeze(-1)
                        lse_c = jax.nn.logsumexp(lg_c, axis=-1)
                        ce_c = lse_c - tl_c
                        mk_c = (tc >= 0).astype(jnp.float32)
                        ew_c = mk_c * wc
                        return jnp.sum(ce_c * ew_c), jnp.sum(ew_c)

                    if mtp_n_chunks == 1:
                        m_lsum, m_msum = _mtp_ce_chunk(h_m_scaled, tgt_m, w_m_all)
                    else:
                        mtp_scan_fn = lambda _, inp: (None, _mtp_ce_chunk(inp[0], inp[1], inp[2]))
                        mtp_scan_fn = jax.checkpoint(mtp_scan_fn) if (use_remat or mtp_n_chunks > 2) else mtp_scan_fn
                        hc_s = jnp.swapaxes(h_m_scaled.reshape(B, mtp_n_chunks, mtp_chunk_t, surface_dim), 0, 1)
                        tc_s = jnp.swapaxes(tgt_m.reshape(B, mtp_n_chunks, mtp_chunk_t), 0, 1)
                        wc_s = jnp.swapaxes(w_m_all.reshape(B, mtp_n_chunks, mtp_chunk_t), 0, 1)
                        _, (c_ls, c_ms) = lax.scan(mtp_scan_fn, None, (hc_s, tc_s, wc_s))
                        m_lsum = jnp.sum(c_ls)
                        m_msum = jnp.sum(c_ms)

                    mtp_loss_m = m_lsum / jnp.maximum(m_msum, 1.0)
                    mtp_loss_sum = mtp_loss_sum + (0.3 / float(config.num_mtp_heads - 1)) * mtp_loss_m
                    h_prev = h_m
            base_loss = base_loss + mtp_loss_sum

        if energy_loss is not None and getattr(config, "use_energy_regularization", False):
            base_loss = base_loss + float(getattr(config, "energy_reg_weight", 0.01)) * (energy_loss / max(thinking_cycles, 1))

        # Optional Temporal Router supervision (Strictly 0.0 during pretraining to allow free exploration)
        router_weight = float(getattr(config, "router_loss_weight", 0.0))
        if router_weight > 0.0:
            w_r = params.get("motor.temporal_router.weight")
            b_r = params.get("motor.temporal_router.bias")
            if w_r is not None and b_r is not None:
                router_logits = jnp.matmul(prompt_flux.astype(jnp.float32), w_r.T) + b_r
                act_id = getattr(config, "tool_token_id", None) or getattr(config, "act_token_id", 31) if config is not None else 31
                th_id = getattr(config, "think_token_id", 29) if config is not None else 29
                tgt_act = jnp.any(targets == act_id, axis=-1).astype(jnp.float32)
                tgt_th = jnp.any(targets == th_id, axis=-1).astype(jnp.float32)
                tgt_an = jnp.ones_like(tgt_act)
                tgt_gates = jnp.stack([tgt_th, tgt_act, tgt_an], axis=-1)
                max_val = jnp.maximum(router_logits, 0.0)
                router_bce = max_val - router_logits * tgt_gates + jnp.log1p(jnp.exp(-jnp.abs(router_logits)))
                gate_loss = jnp.mean(router_bce)
                return base_loss + router_weight * gate_loss

        return base_loss

    scan_fn = jax.checkpoint(_emit) if use_remat else _emit

    if targets is not None:
        _, (all_loss, all_mask, all_raw_ce) = lax.scan(scan_fn, (state, init_refractory, init_plan, init_thought), jnp.arange(target_len))
        mask_denom = jnp.maximum(jnp.sum(all_mask), 1.0)
        opt_ce = jnp.sum(all_loss) / mask_denom
        raw_ce = jnp.sum(all_raw_ce) / mask_denom
        base_ce = opt_ce + lax.stop_gradient(raw_ce - opt_ce)
        if ponder_cost is not None and (getattr(config, "use_adaptive_thinking", False) or getattr(config, "use_confidence_thinking", False)):
            base_ce = base_ce + float(getattr(config, "thinking_cost_weight", 0.001)) * ponder_cost
        if delib_halt_logits is not None and getattr(config, "use_confidence_thinking", False):
            conf_w = float(getattr(config, "thinking_confidence_loss_weight", 0.15))
            if conf_w > 0.0:
                per_sample_ce = jnp.sum(all_raw_ce, axis=0) / jnp.maximum(jnp.sum(all_mask, axis=0), 1.0)
                conf_loss = _compute_calibrated_thinking_confidence_loss(delib_halt_logits, per_sample_ce, targets, config)
                base_ce = base_ce + conf_w * conf_loss
        if energy_loss is not None and getattr(config, "use_energy_regularization", False):
            base_ce = base_ce + float(getattr(config, "energy_reg_weight", 0.01)) * (energy_loss / max(thinking_cycles, 1))
        router_weight = float(getattr(config, "router_loss_weight", 0.0))
        if router_weight > 0.0:
            w_r = params.get("motor.temporal_router.weight")
            b_r = params.get("motor.temporal_router.bias")
            if w_r is not None and b_r is not None:
                router_logits = jnp.matmul(prompt_flux.astype(jnp.float32), w_r.T) + b_r
                act_id = getattr(config, "tool_token_id", None) or getattr(config, "act_token_id", 31) if config is not None else 31
                th_id = getattr(config, "think_token_id", 29) if config is not None else 29
                tgt_act = jnp.any(targets == act_id, axis=-1).astype(jnp.float32)
                tgt_th = jnp.any(targets == th_id, axis=-1).astype(jnp.float32)
                tgt_an = jnp.ones_like(tgt_act)
                tgt_gates = jnp.stack([tgt_th, tgt_act, tgt_an], axis=-1)
                max_val = jnp.maximum(router_logits, 0.0)
                router_bce = max_val - router_logits * tgt_gates + jnp.log1p(jnp.exp(-jnp.abs(router_logits)))
                gate_loss = jnp.mean(router_bce)
                return base_ce + router_weight * gate_loss
        return base_ce

    _, all_logits = lax.scan(scan_fn, (state, init_refractory, init_plan, init_thought), jnp.arange(target_len))
    return jnp.swapaxes(all_logits, 0, 1)



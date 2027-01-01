"""
CerebroSpheroid V6: Trimodal (Text + Vision + Audio) Pretraining Blend
======================================================================

Coordinates simultaneous pretraining of all three modality heads:
  - `text`   : ByteTokenizerV6 (vocab_size=272) + H-Net Dynamic Chunking
  - `vision` : `encode_image_stem` ([B, 3, H, W] -> [B, P, visual_dim])
  - `audio`  : `encode_audio_stem` ([B, T_samples] -> [B, T_frames, audio_dim])

Uses static padding buckets for zero XLA recompilation jitter on TPU/GPU and
keeps all three modalities actively trained from Step 0 across 100% unlocked
concentric shells.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


DEFAULT_TRIMODAL_BLEND_PATH: Path = (
    Path(__file__).resolve().parent.parent / "configs" / "v6_trimodal_pretrain_blend.json"
)


@dataclass(frozen=True)
class TrimodalSource:
    tag: str
    modality: str
    hf_dataset: str
    hf_config: Optional[str]
    default_head_role: str
    notes: str = ""
    hf_split: str = "train"


@dataclass(frozen=True)
class TrimodalStage:
    name: str
    progress_start: float
    progress_end: float
    modality_targets: Dict[str, float]
    source_weights: Dict[str, float]


@dataclass(frozen=True)
class TrimodalSampleSpec:
    stage_name: str
    modality: str
    source: TrimodalSource
    default_head_role: str
    image_size: Optional[int]
    audio_num_samples: Optional[int]
    text_seq_len: int
    loop_budget: int = 1


class TrimodalBlendScheduler:
    """Loads, validates, and samples from the V6 Text + Vision + Audio pretraining blend."""

    def __init__(self, config_path: Optional[str | Path] = None) -> None:
        path = Path(config_path) if config_path is not None else DEFAULT_TRIMODAL_BLEND_PATH
        with path.open("r", encoding="utf-8") as f:
            raw: Dict[str, Any] = json.load(f)

        self.config_path = path
        self.blend_name: str = str(raw["blend_name"])
        self.modality_buckets: Dict[str, Dict[str, Any]] = dict(raw["modality_buckets"])
        self.min_modality_share: float = float(
            raw.get("invariants", {}).get("min_modality_share_per_stage", 0.12)
        )
        invariants = raw.get("invariants", {})
        self.loop_budget_choices: Tuple[int, ...] = tuple(
            int(b) for b in invariants.get("loop_budget_choices", [1, 2, 3, 4, 5, 6, 7, 8])
        )
        self.loop_budget_probs: Tuple[float, ...] = tuple(
            float(p) for p in invariants.get("loop_budget_probs", [0.125] * len(self.loop_budget_choices))
        )
        self.sources: Dict[str, TrimodalSource] = {}
        for s in raw["sources"]:
            src = TrimodalSource(
                tag=str(s["tag"]),
                modality=str(s["modality"]),
                hf_dataset=str(s["hf_dataset"]),
                hf_config=s.get("hf_config"),
                default_head_role=str(s.get("default_head_role", "draft")),
                notes=str(s.get("notes", "")),
                hf_split=str(s.get("hf_split") or "train"),
            )
            self.sources[src.tag] = src

        self.stages: List[TrimodalStage] = [
            TrimodalStage(
                name=str(st["name"]),
                progress_start=float(st["progress_start"]),
                progress_end=float(st["progress_end"]),
                modality_targets={str(k): float(v) for k, v in st["modality_targets"].items()},
                source_weights={str(k): float(v) for k, v in st["source_weights"].items()},
            )
            for st in raw["stages"]
        ]
        self.validate()

    def validate(self) -> None:
        assert self.stages, "Trimodal blend must define at least one stage."
        assert abs(self.stages[0].progress_start - 0.0) < 1e-6
        assert abs(self.stages[-1].progress_end - 1.0) < 1e-6

        for idx, stage in enumerate(self.stages):
            if idx > 0:
                prev_end = self.stages[idx - 1].progress_end
                assert abs(stage.progress_start - prev_end) < 1e-6
            total_w = sum(stage.source_weights.values())
            assert abs(total_w - 1.0) < 1e-6, (
                f"Stage {stage.name} source_weights sum to {total_w:.6f}, expected 1.0."
            )
            mod_sums = {"text": 0.0, "vision": 0.0, "audio": 0.0}
            for tag, w in stage.source_weights.items():
                assert tag in self.sources, f"Unknown source {tag!r} in {stage.name}"
                mod_sums[self.sources[tag].modality] += w
            for mod, m_sum in mod_sums.items():
                target = stage.modality_targets[mod]
                assert abs(m_sum - target) < 1e-6, (
                    f"Stage {stage.name} modality {mod!r} sums to {m_sum:.6f}, target {target:.6f}"
                )
                assert m_sum >= self.min_modality_share - 1e-6, (
                    f"Stage {stage.name} modality {mod!r} share {m_sum:.3f} < floor {self.min_modality_share}"
                )

    def get_stage(self, progress: float) -> TrimodalStage:
        p = max(0.0, min(1.0, float(progress)))
        for stage in self.stages:
            if stage.progress_start <= p < stage.progress_end:
                return stage
        return self.stages[-1]

    def get_modality_shares(self, progress: float) -> Dict[str, float]:
        return dict(self.get_stage(progress).modality_targets)

    def sample(
        self,
        progress: float,
        rng: Optional[random.Random] = None,
    ) -> TrimodalSampleSpec:
        """Sample a single trimodal pretraining batch spec with static bucket sizes."""
        r = rng if rng is not None else random
        stage = self.get_stage(progress)
        tags = list(stage.source_weights.keys())
        weights = [stage.source_weights[t] for t in tags]
        src = self.sources[r.choices(tags, weights=weights, k=1)[0]]

        img_size = (
            int(self.modality_buckets["vision"]["default_image_size"])
            if src.modality == "vision"
            else None
        )
        audio_samples = (
            int(self.modality_buckets["audio"]["default_num_samples"])
            if src.modality == "audio"
            else None
        )
        text_len = int(self.modality_buckets["text"]["default_seq_len"])
        loop_budget = int(
            r.choices(self.loop_budget_choices, weights=self.loop_budget_probs, k=1)[0]
        )
        return TrimodalSampleSpec(
            stage_name=stage.name,
            modality=src.modality,
            source=src,
            default_head_role=src.default_head_role,
            image_size=img_size,
            audio_num_samples=audio_samples,
            text_seq_len=text_len,
            loop_budget=loop_budget,
        )


def pad_or_crop_image_nchw(
    img: np.ndarray,
    target_size: int = 256,
) -> np.ndarray:
    """Letterbox-pad/crop an RGB image `[3, H, W]` into a static `[3, target_size, target_size]` float32 array in `[-1, 1]`."""
    arr = np.asarray(img, dtype=np.float32)
    assert arr.ndim == 3 and arr.shape[0] == 3, f"Expected [3, H, W], got {arr.shape}"
    _, h, w = arr.shape
    out = np.zeros((3, target_size, target_size), dtype=np.float32)
    ch = min(h, target_size)
    cw = min(w, target_size)
    out[:, :ch, :cw] = arr[:, :ch, :cw]
    return np.clip(out, -1.0, 1.0)


def pad_or_crop_audio_1d(
    waveform: np.ndarray,
    target_samples: int = 40960,
) -> np.ndarray:
    """Pad or truncate 16 kHz mono PCM waveform to static `[target_samples]` float32 in `[-1, 1]`."""
    arr = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if arr.shape[0] >= target_samples:
        return np.clip(arr[:target_samples], -1.0, 1.0)
    out = np.zeros((target_samples,), dtype=np.float32)
    out[: arr.shape[0]] = arr
    return np.clip(out, -1.0, 1.0)


def decode_image_to_nchw(
    img_obj: Any,
    target_size: int = 256,
) -> Optional[np.ndarray]:
    """Convert a PIL image or HWC/CHW ndarray into static `[3, target_size, target_size]` float32 in `[-1, 1]`."""
    if img_obj is None:
        return None
    try:
        # Handle PIL.Image without hard dependency on Pillow
        if hasattr(img_obj, "convert") and hasattr(img_obj, "resize"):
            pil = img_obj.convert("RGB").resize((target_size, target_size))
            arr = np.asarray(pil, dtype=np.float32) / 127.5 - 1.0  # [H, W, 3]
            return np.clip(arr.transpose(2, 0, 1), -1.0, 1.0)
        arr = np.asarray(img_obj, dtype=np.float32)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=0)
        elif arr.ndim == 3 and arr.shape[-1] in (1, 3, 4) and arr.shape[0] != 3:
            if arr.shape[-1] == 1:
                arr = np.repeat(arr, 3, axis=-1)
            elif arr.shape[-1] == 4:
                arr = arr[:, :, :3]
            arr = arr.transpose(2, 0, 1)
        if arr.ndim != 3 or arr.shape[0] != 3:
            return None
        if arr.max() > 1.5 or arr.min() >= 0.0:
            scale = 127.5 if arr.max() > 1.5 else 0.5
            arr = arr / scale - 1.0
        return pad_or_crop_image_nchw(arr, target_size=target_size)
    except Exception as exc:
        if not getattr(decode_image_to_nchw, "_warned", False):
            print(f"[trimodal] image decode error (suppressing repeats): {exc}", flush=True)
            decode_image_to_nchw._warned = True  # type: ignore[attr-defined]
        return None


def decode_audio_to_1d(
    audio_obj: Any,
    target_samples: int = 40960,
    target_sr: int = 16000,
) -> Optional[np.ndarray]:
    """Convert a datasets AudioDecoder, HF audio dict (`array`/`bytes`), or 1D/2D array to `[target_samples]` float32."""
    if audio_obj is None:
        return None
    try:
        sr = target_sr
        if hasattr(audio_obj, "get_all_samples"):
            samples = audio_obj.get_all_samples()
            data = getattr(samples, "data", samples)
            if hasattr(data, "detach"):
                data = data.detach().cpu().numpy()
            arr = np.asarray(data, dtype=np.float32)
            sr = int(getattr(samples, "sample_rate", target_sr) or target_sr)
        elif isinstance(audio_obj, dict) and "array" in audio_obj and audio_obj["array"] is not None:
            arr = np.asarray(audio_obj["array"], dtype=np.float32)
            sr = int(audio_obj.get("sampling_rate", target_sr) or target_sr)
        elif isinstance(audio_obj, dict) and audio_obj.get("bytes"):
            import io
            import soundfile as sf
            arr, sr_in = sf.read(io.BytesIO(audio_obj["bytes"]), dtype="float32", always_2d=False)
            sr = int(sr_in or target_sr)
        else:
            arr = np.asarray(audio_obj, dtype=np.float32)
        if arr.ndim == 2:
            # Downmix stereo -> mono
            arr = arr.mean(axis=0 if arr.shape[0] <= 2 else -1)
        arr = arr.reshape(-1)
        if arr.size == 0:
            return None
        if sr > 0 and sr != target_sr:
            new_len = max(1, int(round(arr.shape[0] * (float(target_sr) / float(sr)))))
            arr = np.interp(
                np.linspace(0.0, 1.0, new_len, dtype=np.float32),
                np.linspace(0.0, 1.0, arr.shape[0], dtype=np.float32),
                arr,
            ).astype(np.float32)
        peak = float(np.max(np.abs(arr)))
        if peak > 1.0:
            arr = arr / peak
        return pad_or_crop_audio_1d(arr, target_samples=target_samples)
    except Exception as exc:
        if not getattr(decode_audio_to_1d, "_warned", False):
            print(f"[trimodal] audio decode error (suppressing repeats): {exc}", flush=True)
            decode_audio_to_1d._warned = True  # type: ignore[attr-defined]
        return None


def extract_caption_text(row: Dict[str, Any]) -> str:
    """Extract paired text/caption/transcript string from heterogeneous HF dataset rows."""
    for key in ("text", "caption", "sentence", "transcript", "ground_truth", "content", "code"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            # Unwrap synthdog-en JSON OCR wrapper: {"gt_parse": {"text_sequence": "..."}}
            if key == "ground_truth" and val.lstrip().startswith("{"):
                try:
                    parsed = json.loads(val)
                    seq = (parsed.get("gt_parse") or {}).get("text_sequence")
                    if isinstance(seq, str) and seq.strip():
                        return seq.strip()
                except json.JSONDecodeError:
                    pass
            # Normalize ALL-CAPS unpunctuated ASR transcripts (e.g. LibriSpeech) to sentence case
            text_out = val.strip()
            if len(text_out) >= 12 and text_out.isupper() and not any(c in text_out for c in ".!?;:"):
                text_out = text_out.capitalize()
            return text_out
        if isinstance(val, list) and val and isinstance(val[0], str):
            return " ".join(s for s in val if s).strip()
    convs = row.get("conversations")
    if isinstance(convs, list):
        parts: List[str] = []
        for turn in convs:
            if isinstance(turn, dict):
                v = turn.get("value") or turn.get("content") or ""
                if isinstance(v, str) and v.strip():
                    parts.append(v.strip())
        if parts:
            return " ".join(parts)
    return ""


def load_trimodal_blend(
    config_path: Optional[str | Path] = None,
) -> TrimodalBlendScheduler:
    """Factory helper returning a validated V6 TrimodalBlendScheduler."""
    return TrimodalBlendScheduler(config_path=config_path)

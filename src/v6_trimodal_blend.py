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


def load_trimodal_blend(
    config_path: Optional[str | Path] = None,
) -> TrimodalBlendScheduler:
    """Factory helper returning a validated V6 TrimodalBlendScheduler."""
    return TrimodalBlendScheduler(config_path=config_path)

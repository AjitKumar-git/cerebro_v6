"""
CerebroSpheroid V6: 3-Head Pretraining Dataset Blend Scheduler
==============================================================

Provides a 100% loss-bearing, zero-SFT contiguous pretraining mixture that
simultaneously trains all three V6 Pass Specialization heads from Step 0:

  - Head 0 (`draft`)    : Fast gist synthesis, fluent prose/code syntax, C=1 drafting
  - Head 1 (`verify`)   : Exact factual grounding, entity/digit recall, DP-SBA lookup
  - Head 2 (`critique`) : Multi-step proofs, error detection, worked examples & review

Every stage guarantees all three heads receive >= 15% of tokens so no head
starves and there is zero late-stage distribution cliff.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_BLEND_CONFIG_PATH: Path = (
    Path(__file__).resolve().parent.parent / "configs" / "v6_three_head_blend.json"
)


@dataclass(frozen=True)
class BlendSource:
    tag: str
    hf_dataset: str
    hf_config: Optional[str]
    head: str
    head_id: int
    min_quality_score: Optional[float]
    notes: str = ""


@dataclass(frozen=True)
class BlendStage:
    name: str
    progress_start: float
    progress_end: float
    head_targets: Dict[str, float]
    source_weights: Dict[str, float]


@dataclass(frozen=True)
class SampledBatchSpec:
    stage_name: str
    source: BlendSource
    target_head: str
    target_head_id: int
    loop_budget: int
    is_cross_head: bool


class ThreeHeadBlendScheduler:
    """Loads, validates, and samples from the V6 3-head pretraining blend."""

    def __init__(self, config_path: Optional[str | Path] = None) -> None:
        path = Path(config_path) if config_path is not None else DEFAULT_BLEND_CONFIG_PATH
        with path.open("r", encoding="utf-8") as f:
            raw: Dict[str, Any] = json.load(f)

        self.config_path = path
        self.blend_name: str = str(raw["blend_name"])
        self.heads: Dict[str, Dict[str, Any]] = {
            meta["name"]: {"head_id": int(hid), **meta}
            for hid, meta in raw["heads"].items()
        }
        self.sources: Dict[str, BlendSource] = {}
        for s in raw["sources"]:
            src = BlendSource(
                tag=str(s["tag"]),
                hf_dataset=str(s["hf_dataset"]),
                hf_config=s.get("hf_config"),
                head=str(s["head"]),
                head_id=int(s["head_id"]),
                min_quality_score=(
                    float(s["min_quality_score"])
                    if s.get("min_quality_score") is not None
                    else None
                ),
                notes=str(s.get("notes", "")),
            )
            self.sources[src.tag] = src

        self.stages: List[BlendStage] = [
            BlendStage(
                name=str(st["name"]),
                progress_start=float(st["progress_start"]),
                progress_end=float(st["progress_end"]),
                head_targets={str(k): float(v) for k, v in st["head_targets"].items()},
                source_weights={str(k): float(v) for k, v in st["source_weights"].items()},
            )
            for st in raw["stages"]
        ]
        self.cross_head_mixing_prob: float = float(raw.get("cross_head_mixing_prob", 0.20))
        self.cross_head_loop_budgets: Tuple[int, ...] = tuple(
            int(b) for b in raw.get("cross_head_loop_budgets", [1, 2, 3, 4])
        )
        self.cross_head_loop_probs: Tuple[float, ...] = tuple(
            float(p) for p in raw.get("cross_head_loop_probs", [0.15, 0.40, 0.25, 0.20])
        )
        self.min_head_share: float = float(
            raw.get("invariants", {}).get("min_head_share_per_stage", 0.15)
        )
        self.validate()

    def validate(self) -> None:
        """Verify simplex normalization, contiguous stage coverage, and head floors."""
        assert self.stages, "Blend must define at least one stage."
        assert abs(self.stages[0].progress_start - 0.0) < 1e-6, "First stage must start at 0.0."
        assert abs(self.stages[-1].progress_end - 1.0) < 1e-6, "Final stage must end at 1.0."

        for idx, stage in enumerate(self.stages):
            if idx > 0:
                prev_end = self.stages[idx - 1].progress_end
                assert abs(stage.progress_start - prev_end) < 1e-6, (
                    f"Gap/overlap between stages at {prev_end} vs {stage.progress_start}"
                )
            total_w = sum(stage.source_weights.values())
            assert abs(total_w - 1.0) < 1e-6, (
                f"Stage {stage.name} source weights sum to {total_w:.6f}, expected 1.0."
            )
            head_sums: Dict[str, float] = {h: 0.0 for h in self.heads}
            for tag, w in stage.source_weights.items():
                assert tag in self.sources, f"Unknown source tag {tag!r} in {stage.name}"
                head_sums[self.sources[tag].head] += w

            for h_name, h_sum in head_sums.items():
                target = stage.head_targets[h_name]
                assert abs(h_sum - target) < 1e-6, (
                    f"Stage {stage.name} head {h_name!r} sums to {h_sum:.6f}, target {target:.6f}"
                )
                assert h_sum >= self.min_head_share - 1e-6, (
                    f"Stage {stage.name} head {h_name!r} share {h_sum:.3f} < floor {self.min_head_share}"
                )

    def get_stage(self, progress: float) -> BlendStage:
        """Return the active BlendStage for normalized progress in `[0.0, 1.0]`."""
        p = max(0.0, min(1.0, float(progress)))
        for stage in self.stages:
            if stage.progress_start <= p < stage.progress_end:
                return stage
        return self.stages[-1]

    def get_head_shares(self, progress: float) -> Dict[str, float]:
        """Return aggregate `(draft, verify, critique)` token shares at `progress`."""
        stage = self.get_stage(progress)
        return dict(stage.head_targets)

    def sample(
        self,
        progress: float,
        rng: Optional[random.Random] = None,
    ) -> SampledBatchSpec:
        """Sample a contiguous pretraining source and its matching head/loop budget."""
        r = rng if rng is not None else random
        stage = self.get_stage(progress)
        tags = list(stage.source_weights.keys())
        weights = [stage.source_weights[t] for t in tags]
        chosen_tag = r.choices(tags, weights=weights, k=1)[0]
        src = self.sources[chosen_tag]

        is_cross = r.random() < self.cross_head_mixing_prob
        if is_cross:
            budget = r.choices(
                self.cross_head_loop_budgets,
                weights=self.cross_head_loop_probs,
                k=1,
            )[0]
            # Map budget cleanly to dominant specialist role while training cross-domain transfer
            if budget == 1:
                head_name = "draft"
            elif budget == 2:
                head_name = "verify"
            else:
                head_name = "critique"
            head_id = int(self.heads[head_name]["head_id"])
        else:
            head_name = src.head
            head_id = src.head_id
            budget = int(self.heads[head_name]["default_loop_budget"])

        return SampledBatchSpec(
            stage_name=stage.name,
            source=src,
            target_head=head_name,
            target_head_id=head_id,
            loop_budget=budget,
            is_cross_head=is_cross,
        )

    def format_summary_table(self) -> str:
        """Return a concise Markdown summary of the 3-head blend schedule."""
        lines = [
            f"| Stage | Progress | `draft` (0) | `verify` (1) | `critique` (2) |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
        for st in self.stages:
            lines.append(
                f"| `{st.name}` | {st.progress_start*100:.0f}%–{st.progress_end*100:.0f}% | "
                f"{st.head_targets['draft']*100:.0f}% | "
                f"{st.head_targets['verify']*100:.0f}% | "
                f"{st.head_targets['critique']*100:.0f}% |"
            )
        return "\n".join(lines)


def load_three_head_blend(
    config_path: Optional[str | Path] = None,
) -> ThreeHeadBlendScheduler:
    """Factory helper returning a validated V6 ThreeHeadBlendScheduler."""
    return ThreeHeadBlendScheduler(config_path=config_path)

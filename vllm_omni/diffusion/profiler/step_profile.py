# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in per-step DiT denoise profiler.

The MiniMax-H3 image pipeline streams DiT blocks through the distributed
layerwise-offload (DLO) path on Steps 0/1 and runs from the resident W8A8
cache on later steps.  Which step spends its time in H2D/AllGather versus
compute is not visible from the existing whole-pipeline stage timers, so this
module records one record per denoise step:

* wall time of the step (device-synchronised),
* DLO H2D bytes and AllGather bytes issued during the step,
* number of DLO block transfers / skipped transfers,
* W8A8 weight-cache hits/misses and resident entry count.

Enable with ``H3_STEP_PROFILE=1``; optionally set
``H3_STEP_PROFILE_OUT=/path/step_profile.json`` to dump the records as JSON
(rank suffix ``.r<rank>`` is inserted before the extension) and
``H3_STEP_PROFILE_LOG=1`` to emit one log line per step.

The profiler is disabled by default.  When disabled every entry point is a
single environment lookup and returns ``None``/``False``, so the serving path
is unchanged.
"""

from __future__ import annotations

import json
import os
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)

_TRUE_VALUES = {"1", "true", "yes", "on"}


def enabled() -> bool:
    """Return whether per-step profiling is requested for this process."""
    return os.environ.get("H3_STEP_PROFILE", "").strip().lower() in _TRUE_VALUES


def _log_per_step() -> bool:
    return os.environ.get("H3_STEP_PROFILE_LOG", "").strip().lower() in _TRUE_VALUES


class StepProfiler:
    """Accumulates per-step counters for one worker process."""

    def __init__(self) -> None:
        self.steps: list[dict[str, Any]] = []
        self.requests: list[dict[str, Any]] = []
        self.rank: int | None = None
        # Lifetime totals, used as deltas around each step.
        self.h2d_bytes = 0
        self.allgather_bytes = 0
        self.prefetches = 0
        self._step_start: dict[str, int] | None = None
        self._flushed = False

    # ------------------------------------------------------------------ #
    #  DLO transfer accounting (called from the offload backend)         #
    # ------------------------------------------------------------------ #
    def add_transfer(self, *, h2d_bytes: int = 0, allgather_bytes: int = 0) -> None:
        """Record one block transfer (H2D of the local shard and/or AllGather)."""
        self.h2d_bytes += max(0, int(h2d_bytes))
        self.allgather_bytes += max(0, int(allgather_bytes))
        self.prefetches += 1

    # ------------------------------------------------------------------ #
    #  Step boundaries (called from the denoise loop)                    #
    # ------------------------------------------------------------------ #
    def start_step(self, step: int, *, cache: Any = None, bypass: Any = None, dummy: bool = False) -> None:
        self._step_start = {
            "step": int(step),
            "dummy": bool(dummy),
            "h2d_bytes": self.h2d_bytes,
            "allgather_bytes": self.allgather_bytes,
            "prefetches": self.prefetches,
            "hits": int(getattr(cache, "hits", 0) or 0),
            "misses": int(getattr(cache, "misses", 0) or 0),
            "entries": len(getattr(cache, "_entries", {}) or {}),
            "skipped": int(getattr(bypass, "dlo_blocks_skipped", 0) or 0),
            "prefetch_skipped": int(getattr(bypass, "dlo_prefetches_skipped", 0) or 0),
        }

    def finish_step(self, wall_s: float, *, cache: Any = None, bypass: Any = None) -> dict[str, Any] | None:
        start = self._step_start
        self._step_start = None
        if start is None:
            return None
        rec = {
            "step": start["step"],
            "dummy": start["dummy"],
            "wall_s": round(float(wall_s), 6),
            "h2d_bytes": self.h2d_bytes - start["h2d_bytes"],
            "allgather_bytes": self.allgather_bytes - start["allgather_bytes"],
            "prefetches": self.prefetches - start["prefetches"],
            "dlo_blocks_skipped": int(getattr(bypass, "dlo_blocks_skipped", 0) or 0) - start["skipped"],
            "dlo_prefetches_skipped": int(getattr(bypass, "dlo_prefetches_skipped", 0) or 0)
            - start["prefetch_skipped"],
            "w8a8_hits": int(getattr(cache, "hits", 0) or 0) - start["hits"],
            "w8a8_misses": int(getattr(cache, "misses", 0) or 0) - start["misses"],
            "w8a8_entries": len(getattr(cache, "_entries", {}) or {}),
        }
        self.steps.append(rec)
        if _log_per_step():
            logger.info(
                "[H3-StepProfile] rank=%s step=%d dummy=%d wall=%.3fs h2d=%.1fMiB ag=%.1fMiB "
                "prefetch=%d dlo_skip=%d prefetch_skip=%d w8a8_hit=%d miss=%d entries=%d",
                self.rank if self.rank is not None else -1,
                rec["step"],
                int(rec["dummy"]),
                rec["wall_s"],
                rec["h2d_bytes"] / (1024.0**2),
                rec["allgather_bytes"] / (1024.0**2),
                rec["prefetches"],
                rec["dlo_blocks_skipped"],
                rec["dlo_prefetches_skipped"],
                rec["w8a8_hits"],
                rec["w8a8_misses"],
                rec["w8a8_entries"],
            )
        return rec

    # ------------------------------------------------------------------ #
    #  Output                                                            #
    # ------------------------------------------------------------------ #
    def flush(self, *, rank: int | None = None) -> str | None:
        """Write the collected records to ``H3_STEP_PROFILE_OUT`` if set."""
        if rank is not None:
            self.rank = int(rank)
        out = os.environ.get("H3_STEP_PROFILE_OUT", "").strip()
        if not out:
            return None
        path = out
        if self.rank is not None and "{rank}" in out:
            path = out.format(rank=self.rank)
        elif self.rank is not None:
            root, ext = os.path.splitext(out)
            path = f"{root}.r{self.rank}{ext}"
        payload = {
            "rank": self.rank,
            "steps": self.steps,
            "h2d_bytes": self.h2d_bytes,
            "allgather_bytes": self.allgather_bytes,
            "prefetches": self.prefetches,
        }
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.requests.append(payload)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"rank": self.rank, "requests": self.requests}, fh, ensure_ascii=False, indent=1)
        self.steps = []
        self._step_start = None
        self._flushed = True
        return path

    def reset(self) -> None:
        self.steps.clear()
        self.requests.clear()
        self.h2d_bytes = 0
        self.allgather_bytes = 0
        self.prefetches = 0
        self._step_start = None


_PROFILER: StepProfiler | None = None


def get() -> StepProfiler | None:
    """Return the process-local profiler, or ``None`` when disabled."""
    global _PROFILER
    if not enabled():
        return None
    if _PROFILER is None:
        _PROFILER = StepProfiler()
    return _PROFILER

"""Optional per-device CUDA allocator cache management."""

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real
from typing import Optional

from ..conditional import torch
from ..stopwatch import StopwatchManager
from . import runtime


@dataclass(frozen=True)
class CUDACachePolicy:
    """Clear unused allocator blocks when any configured trigger fires."""

    clear_step: int | None = None
    clear_epoch: int | None = None
    clear_threshold: float | None = None

    @classmethod
    def from_config(
        cls, config: Mapping | None, world_size: int
    ) -> Optional["CUDACachePolicy"]:
        """Validate base.cuda_cache even on CPU, returning None when inactive."""
        if config is None:
            return None
        if not isinstance(config, Mapping):
            raise TypeError("base.cuda_cache must be a mapping.")
        policy = cls(**config)
        for key in ("clear_step", "clear_epoch"):
            value = getattr(policy, key)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"base.cuda_cache.{key} must be a positive integer.")
        threshold = policy.clear_threshold
        if threshold is not None and (
            isinstance(threshold, bool)
            or not isinstance(threshold, Real)
            or not 0 < threshold < 1
        ):
            raise ValueError(
                "base.cuda_cache.clear_threshold must be between 0 and 1 (exclusive)."
            )
        if not world_size or policy == cls() or not runtime.cuda_is_available():
            return None
        return policy

    def before_step(
        self,
        watch: StopwatchManager,
        iteration: int | None,
        epoch: float | None = None,
        steps_per_epoch: int | None = None,
    ) -> bool:
        """Check the current device before loading a batch, clearing at most once.

        The driver supplies zero-based iterations and the epoch at the *end*
        of this batch. Validation has its own step counter and no epoch clock.
        """
        watch.start("cuda_cache")
        clear = False
        if iteration is not None and iteration > 0:
            if self.clear_step:
                clear = iteration % self.clear_step == 0
            if self.clear_epoch and epoch is not None and steps_per_epoch:
                # Detect the boundary crossed by the preceding step, including
                # fractional epoch offsets restored from a checkpoint.
                previous = epoch - 1 / steps_per_epoch + 1e-10
                clear |= (
                    previous >= self.clear_epoch
                    and previous % self.clear_epoch < 1 / steps_per_epoch
                )
        if not clear and self.clear_threshold is not None:
            total = torch.cuda.get_device_properties(
                torch.cuda.current_device()
            ).total_memory
            clear = runtime.cuda_memory_reserved() > total * self.clear_threshold
        if clear:
            torch.cuda.empty_cache()
        watch.stop("cuda_cache")
        return clear

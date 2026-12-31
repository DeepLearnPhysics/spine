"""Match objects and their label counterparts and vice versa."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numba as nb
import numpy as np
from numba import typed

import spine.math.match
from spine.post.base import PostBase

__all__ = ["MatchProcessor"]


@nb.njit(cache=True)
def _is_strictly_increasing(index: np.ndarray) -> bool:
    """Check sorted uniqueness without allocating a mask for every object.

    Parameters
    ----------
    index : np.ndarray
        One-dimensional array of voxel indexes.

    Returns
    -------
    bool
        Whether every index is greater than the preceding one.
    """
    for i in range(1, len(index)):
        if index[i] <= index[i - 1]:
            return False

    return True


class MatchProcessor(PostBase):
    """Does the matching between reconstructed and true objects."""

    # Name of the post-processor (as specified in the configuration)
    name = "match"

    # Set of data keys needed for this post-processor to operate
    _keys = (("meta", False),)

    def __init__(
        self,
        fragment: bool | Mapping[str, Any] | None = None,
        particle: bool | Mapping[str, Any] | None = None,
        interaction: bool | Mapping[str, Any] | None = None,
        truth_point_mode: str = "points",
        **kwargs: Any,
    ) -> None:
        """Initialize the matching post-processor.

        Parameters
        ----------
        fragment : bool or dict, optional
            Matching flag or configuration for fragments
        particle : bool or dict, optional
            Matching flag or configuration for particles
        interaction : bool or dict, optional
            Matching flag or configuration for interactions
        truth_point_mode : str, default 'points'
            Type of truth points to use to do the matching
        **kwargs : dict, optional
            Matching parameters shared between all matching processes
        """
        # Initialize the necessary matchers
        configs = {
            "fragment": fragment,
            "particle": particle,
            "interaction": interaction,
        }
        self.matchers = {}
        for key, cfg in configs.items():
            if cfg is not None and cfg is not False:
                # Initialize the matcher
                if isinstance(cfg, bool):
                    cfg = {}
                self.matchers[key] = self.Matcher(**cfg, **kwargs)

        assert len(
            self.matchers
        ), "Must specify one of 'fragment', 'particle' or 'interaction'."

        # Initialize the parent class
        super().__init__(list(self.matchers.keys()), "both", truth_point_mode)

    @dataclass
    class Matcher:
        """Simple data class to store matching methods per object.

        Attributes
        ----------
        fn : function
            Function which computes overlaps between pairs of objects
        match_mode : str, default 'both'
            Matching mode. One of 'reco_to_truth', 'truth_to_reco' or 'both'
        overlap_mode : str, default 'iou'
            Overlap estimation method. One of 'count', 'iou', 'dice', 'chamfer'
        min_overlap : float, default 0.
            Overlap value above which a pair is considered a match
        weight_overlap : bool, default False
            Whether to weight the overlap metric
        ghost : bool, default False
            Whether a deghosting process was applied (in which case the indexes
            of the reco and the truth particles do not align)
        use_orig_index : bool, default True
            When matching ghosted reco and truth objects with
            `truth_point_mode='points'`, use the stored provenance information
            to map objects back to the original point cloud. If `False`, fall
            back to recovering indexes from the coordinates and metadata
        """

        fn: Callable[..., np.ndarray] | None = None
        match_mode: str = "both"
        overlap_mode: str = "iou"
        min_overlap: float = 0.0
        weight_overlap: bool = False
        ghost: bool = False
        use_orig_index: bool = True

        # Valid match modes
        _match_modes = ("reco_to_truth", "truth_to_reco", "both", "all")

        # Valid overlap modes
        _overlap_modes = ("count", "iou", "dice", "chamfer")

        def __post_init__(self) -> None:
            """Check that the values provided are valid."""
            # Check match mode
            assert self.match_mode in self._match_modes, (
                f"Invalid matching mode: {self.match_mode}. Must be one "
                f"of {self._match_modes}."
            )

            # Check the overlap mode
            assert self.overlap_mode in self._overlap_modes, (
                f"Invalid overlap computation mode: {self.overlap_mode}. "
                f"Must be one of {self._overlap_modes}."
            )

            # Check that the overlap mode and weighting are compatible
            assert not self.weight_overlap or self.overlap_mode in [
                "iou",
                "dice",
            ], "Only IoU and Dice-based overlap functions can be weighted."

            # Initialize the match overlap function
            prefix = "overlap" if not self.weight_overlap else "overlap_weighted"
            self.fn = getattr(spine.math.match, f"{prefix}_{self.overlap_mode}")

    def process(self, data: Mapping[str, Any]) -> dict[str, Any]:
        """Match all the requested objects in one entry.

        Parameters
        ----------
        data : dict
            Dictionary of data products
        """
        # Loop over the matchers
        result = {}
        for name, matcher in self.matchers.items():
            # Fetch the required data products
            reco_objs = data[f"reco_{name}s"]
            truth_objs = data[f"truth_{name}s"]

            # Fetch the metadata, if available
            meta = data.get("meta", None)

            # Pass it to the individual processor
            res_one = self.process_single(reco_objs, truth_objs, matcher, name, meta)
            result.update(**res_one)

        return result

    @staticmethod
    def prepare_overlap_index(index: np.ndarray) -> np.ndarray:
        """Cast overlap indexes to int64 and ensure sorted unique order.

        Most object index arrays are already sorted because they are built from
        `np.where(...)`. This check avoids paying the sort cost unless an
        upstream provenance array arrives unsorted.
        """
        index = np.asarray(index, dtype=np.int64)
        if _is_strictly_increasing(index):
            return index

        return np.unique(index)

    def process_single(
        self,
        reco_objs: Sequence[Any],
        truth_objs: Sequence[Any],
        matcher: MatchProcessor.Matcher,
        name: str,
        meta: Any | None = None,
    ) -> dict[str, Any]:
        """Match all the requested objects in a single category.

        Parameters
        ----------
        reco_objs : Sequence[object]
            List of reconstructed objects
        truth_objs : Sequence[object]
            List of truth objects
        matcher : MatchProcessor.Matcher
            Matching method and function
        name : str
            Object type name
        meta : Meta, optional
            Metadata information to convert position to index
        """
        # Convert the object list into an index/coordinate list
        if matcher.overlap_mode != "chamfer":
            # For overlap matches, use pixel indexes (faster)
            if self.truth_point_mode == "points_g4":
                # If using the g4 points as truth, the indexes of reco and truth
                # do not point to the same point set. In this case, we need to
                # convert the positions to indexes using the metadata information
                assert meta is not None, (
                    "When using separate point sets for reco and truth objects, "
                    "must provide the metadata object to convert positions to "
                    "indexes."
                )
                reco_input = typed.List.empty_list(nb.int64[:])
                for p in reco_objs:
                    coords = self.get_points(p)
                    if p.units != "px":
                        coords = meta.to_px(coords, floor=True)
                    reco_input.append(self.prepare_overlap_index(meta.index(coords)))

                truth_input = typed.List.empty_list(nb.int64[:])
                for p in truth_objs:
                    coords = self.get_points(p)
                    if p.units != "px":
                        coords = meta.to_px(coords, floor=True)
                    truth_input.append(self.prepare_overlap_index(meta.index(coords)))

            elif not matcher.ghost or self.truth_point_mode == "points_adapt":
                # Without ghosting, or if using the adapted points as truth, the
                # indexes of reco and truth always point to the same point set
                reco_input = typed.List.empty_list(nb.int64[:])
                for p in reco_objs:
                    reco_input.append(self.prepare_overlap_index(self.get_index(p)))
                truth_input = typed.List.empty_list(nb.int64[:])
                for p in truth_objs:
                    truth_input.append(self.prepare_overlap_index(self.get_index(p)))

            else:
                if matcher.use_orig_index:
                    # With ghosting and using points as truth, use the stored
                    # provenance to map reco and truth objects back to the
                    # original point cloud.
                    for p in (*reco_objs, *truth_objs):
                        assert len(p.orig_index) == len(p.index), (
                            "Ghost matching with `truth_point_mode='points'` "
                            "and `use_orig_index=True` requires "
                            "valid `orig_index` provenance on all objects."
                        )

                    reco_input = typed.List.empty_list(nb.int64[:])
                    for p in reco_objs:
                        reco_input.append(self.prepare_overlap_index(p.orig_index))
                    truth_input = typed.List.empty_list(nb.int64[:])
                    for p in truth_objs:
                        truth_input.append(self.prepare_overlap_index(p.orig_index))

                else:
                    # Fall back to recovering indexes from the object
                    # coordinates using the metadata object.
                    assert meta is not None, (
                        "Ghost matching with `use_orig_index=False` must "
                        "provide the metadata object to convert positions to "
                        "indexes."
                    )
                    reco_input = typed.List.empty_list(nb.int64[:])
                    for p in reco_objs:
                        coords = self.get_points(p)
                        if p.units != "px":
                            coords = meta.to_px(coords, floor=True)
                        reco_input.append(
                            self.prepare_overlap_index(meta.index(coords))
                        )

                    truth_input = typed.List.empty_list(nb.int64[:])
                    for p in truth_objs:
                        coords = self.get_points(p)
                        if p.units != "px":
                            coords = meta.to_px(coords, floor=True)
                        truth_input.append(
                            self.prepare_overlap_index(meta.index(coords))
                        )

        else:
            # For the chamfer distance, simply use the point positions
            reco_input = typed.List.empty_list(nb.float32[:, :])
            for p in reco_objs:
                reco_input.append(self.get_points(p))
            truth_input = typed.List.empty_list(nb.float32[:, :])
            for p in truth_objs:
                truth_input.append(self.get_points(p))

        # Pass lists to the matching function to compute overlaps
        if len(reco_input) and len(truth_input):
            assert matcher.fn is not None
            ovl_matrix = matcher.fn(reco_input, truth_input)
        else:
            ovl_matrix = np.empty((len(reco_input), len(truth_input)))

        # Make the overlap selection cut, if requested
        if matcher.overlap_mode != "chamfer":
            ovl_valid = ovl_matrix > matcher.min_overlap
        else:
            ovl_valid = ovl_matrix < matcher.min_overlap

        # Produce matches
        result = {}
        if matcher.match_mode != "truth_to_reco":
            pairs, overlaps = self.generate_matches(
                reco_objs, truth_objs, ovl_matrix, ovl_valid
            )
            result[f"{name}_matches_r2t"] = pairs
            result[f"{name}_matches_r2t_overlap"] = overlaps

        if matcher.match_mode != "reco_to_truth":
            pairs, overlaps = self.generate_matches(
                truth_objs, reco_objs, ovl_matrix.T, ovl_valid.T
            )
            result[f"{name}_matches_t2r"] = pairs
            result[f"{name}_matches_t2r_overlap"] = overlaps

        return result

    @staticmethod
    def generate_matches(
        source_objs: Sequence[Any],
        target_objs: Sequence[Any],
        ovl_matrix: np.ndarray,
        ovl_valid: np.ndarray,
    ) -> tuple[list[tuple[Any, Any | None]], list[float]]:
        """Generate pairs for a set of sources and targets.

        Parameters
        ----------
        source_objs : Sequence[object]
            (N) List of source objects
        target_objs : Sequence[object]
            (M) List of truth objects
        ovl_matrix : np.ndarray
            (N, M) Matrix of overlap values
        ovl_valid : np.ndarray
            (N, M) Matrix of overlap validity

        Returns
        -------
        pairs : list[tuple]
            (N) List of (source, target) matched pairs (best match only)
        overlaps : list[float]
            (N) List of overlap between each source and the best matched target
        """
        # Build the matches based on the threshold
        pairs, pair_overlaps = [], []
        for i, s in enumerate(source_objs):
            # Get the list of valid matches
            match_idxs = np.where(ovl_valid[i])[0]
            if not len(match_idxs):
                # If there are no matches, fill dummy values
                s.is_matched = False
                s.match_ids = np.empty(0, dtype=np.int32)
                s.match_overlaps = np.empty(0, dtype=np.float32)

                pairs.append((s, None))
                pair_overlaps.append(-1.0)

            else:
                # If there are matches, order them by decreasing overlap
                overlaps = ovl_matrix[i, match_idxs]
                if len(match_idxs) > 1:
                    perm = np.argsort(overlaps)[::-1]
                    match_idxs = match_idxs[perm]
                    overlaps = overlaps[perm]

                s.is_matched = True
                s.match_ids = match_idxs.astype(np.int32, copy=False)
                s.match_overlaps = overlaps

                best_idx = s.match_ids[0]
                pairs.append((s, target_objs[best_idx]))
                pair_overlaps.append(s.match_overlaps[0])

        # Fill the match lists
        return pairs, pair_overlaps

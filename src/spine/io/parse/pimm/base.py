"""Shared PIMM hit voxelization and particle supervision."""

from __future__ import annotations

from typing import Any

import numpy as np

from spine.constants import PDG_TO_PID
from spine.data import Meta

from ..base import ParserBase
from .voxel import PRIORITY, gather_centres, group


def _shape(code: int | np.ndarray) -> np.ndarray:
    """Map upstream one-based semantic codes to SPINE's five classes.

    Parameters
    ----------
    code : int or np.ndarray
        Upstream semantic codes; unsupported codes become -1.

    Returns
    -------
    np.ndarray
        SPINE class indexes with the same shape as the input.
    """
    return np.array([-1, 0, 1, 3, 2, 4, -1])[np.clip(code, 0, 6)]


class PIMMParserBase(ParserBase):
    """Share one hit grid and overlap selection across all training products.

    Pixel indexes are converted to nominal detector coordinates in mm, then
    voxelized. Metadata uses cm. Charge is summed without energy conversion.
    Label ties use track, Michel, shower, delta, LE, then source row order.
    Unlabelled sensor cells are retained by default. Amplitudes from every
    selected sample are summed, including overlaps with unknown labels.
    Wire hits cannot supply a unique 3D position.
    """

    def __init__(
        self,
        dtype: str,
        voxel_size_mm: float | tuple[float, ...] = 3.0,
        origin_mm: tuple[float, ...] = (0.0, 0.0, 0.0),
        include_unlabeled: bool = True,
        correct_endpoint_times: bool = False,
    ) -> None:
        """Configure the common detector grid.

        Parameters
        ----------
        dtype : str
            Output floating-point dtype.
        voxel_size_mm : float or sequence[float], default 3
            Three physical voxel dimensions in mm.
        origin_mm : sequence[float], default (0, 0, 0)
            Detector grid origin in mm.
        include_unlabeled : bool, default True
            Retain voxels with target -1. The current generic segmentation
            loss does not accept these targets. Disabling this option changes
            the image using truth availability, not detector observability.
        correct_endpoint_times : bool, default False
            Project collected-step endpoints into nominal hit coordinates using
            their times and the stored pixel drift geometry. This temporary
            correction leaves creation/destruction positions unchanged.
        """
        super().__init__(dtype, pimm_event="pimm")
        self.size = tuple(np.broadcast_to(np.asarray(voxel_size_mm, float), (3,)))
        self.origin = tuple(np.asarray(origin_mm, float))
        if len(self.origin) != 3 or not np.isfinite(self.origin).all():
            raise ValueError("origin_mm must contain three finite values.")
        if not np.isfinite(self.size).all() or min(self.size) <= 0:
            raise ValueError("voxel_size_mm must be finite and positive.")
        self.include_unlabeled = include_unlabeled
        self.correct_endpoint_times = correct_endpoint_times
        self.grid = (self.size, self.origin, include_unlabeled)

    def prepare(self, trees: dict[str, Any]) -> dict[str, Any]:
        """Cache an aligned charge image, labels and particle-table references.

        Parameters
        ----------
        trees : dict
            Reader products containing the nested PIMM event.

        Returns
        -------
        dict
            Voxel coordinates, charge, truth references and shared metadata.
        """
        cache = trees.setdefault("_pimm_prepared", {})
        if self.grid in cache:
            return cache[self.grid]
        raw = trees["pimm"]
        hits, table = raw["image"], raw["particle"]
        points = self._coordinates(hits, raw["metadata"])
        values = np.asarray(hits["energy"]).reshape(-1)
        fragment = np.asarray(hits["instance_fragment"]).reshape(-1)
        instance = np.asarray(hits["instance_particle"]).reshape(-1)
        if any(len(col) != len(points) for col in (values, fragment, instance)):
            raise ValueError("PIMM hit and label row counts differ.")
        if not np.isfinite(values).all() or not np.isfinite(points).all():
            raise ValueError("Nonfinite PIMM hit charge or coordinates.")
        for refs in (fragment, instance):
            if np.any((refs < -1) | (refs >= len(table["parent"]))):
                raise ValueError("Invalid PIMM particle-table reference.")

        # A shower fragment can belong to a Michel instance. Use its own
        # shape for segmentation and preserve the instance link for grouping.
        codes = np.asarray(table["fragment_sem_type"])
        if (
            codes.shape != (len(table["parent"]),)
            or not np.issubdtype(codes.dtype, np.integer)
            or np.any((codes < -1) | (codes > 6))
        ):
            raise ValueError("Invalid PIMM fragment semantic labels.")
        shapes = _shape(codes)
        semantic = np.asarray(hits["segment_fragment"]).reshape(-1)
        if (
            len(semantic) != len(points)
            or not np.issubdtype(semantic.dtype, np.integer)
            or np.any((semantic < -1) | (semantic > 4))
        ):
            raise ValueError("Invalid PIMM hit fragment labels.")
        event = self._voxelize(points, values, semantic)
        winner = event.pop("winner")
        if not self.include_unlabeled:
            keep = semantic[winner] >= 0
            winner = winner[keep]
            event["coords"] = event["coords"][keep]
            event["energy"] = event["energy"][keep]
        event.update(
            shape=semantic[winner],
            fragment=fragment[winner],
            instance=instance[winner],
            columns=table,
        )
        event["labels"] = self._particle_labels(event, raw["interaction"], shapes)
        cache[self.grid] = event
        return event

    def _voxelize(
        self, points: np.ndarray, values: np.ndarray, semantic: np.ndarray
    ) -> dict[str, Any]:
        """Sum coincident charge and select one shared label owner per voxel.

        Parameters
        ----------
        points : np.ndarray
            Physical hit coordinates in mm.
        values : np.ndarray
            Signed hit charge in the source units.
        semantic : np.ndarray
            Class labels used to resolve overlaps, including unknown (-1).

        Returns
        -------
        dict
            Sparse coordinates, summed charge, winning rows and cm metadata.
        """
        size = np.asarray(self.size)
        origin = np.asarray(self.origin)
        if points.shape != (len(values), 3) or len(semantic) != len(points):
            raise ValueError("PIMM hit and label row counts differ.")
        if len(points):
            # Real events have many hits per occupied voxel. Grow only when
            # needed, keeping the table a power of two for masked probing.
            capacity = 1 << max(5, (len(points) // 8).bit_length())
            try:
                result = group(points, values, semantic, origin, size, capacity)
                while result is None:
                    capacity *= 2
                    result = group(points, values, semantic, origin, size, capacity)
            except OverflowError:
                result = None
        else:
            result = None
        if result is None:
            # Empty images and grids too wide for a packed key.
            result = self._group_wide(points, values, semantic, origin, size)
        coords, energy, winner, lower_cell, count = result
        lower = (origin + lower_cell * size) / 10.0
        return {
            "coords": coords,
            "energy": energy,
            "winner": winner,
            "meta": Meta(
                lower=lower,
                upper=lower + count * size / 10.0,
                size=size / 10.0,
                count=count,
            ),
        }

    @staticmethod
    def _group_wide(points, values, semantic, origin, size):
        """Reduce arbitrary three-column voxel indices without packing."""
        cells = np.floor((points - origin) / size).astype(np.int64)
        lower_cell = cells.min(axis=0) if len(points) else np.zeros(3, dtype=np.int64)
        relative = cells - lower_cell
        coords, inverse = np.unique(relative, axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        ranks = PRIORITY[semantic + 1]
        # Minimize (semantic precedence, source row) within each voxel without
        # sorting all contributions a second time. Source rows break ties in
        # precisely the same order as the former lexicographic sort.
        winner = np.full(len(coords), np.iinfo(np.int64).max, dtype=np.int64)
        if len(points):
            ranks *= len(points)
            ranks += np.arange(len(points))
            np.minimum.at(winner, inverse, ranks)
            winner %= len(points)
        count = coords.max(axis=0) + 1 if len(points) else np.ones(3, dtype=np.int64)
        return coords, np.bincount(inverse, weights=values), winner, lower_cell, count

    @staticmethod
    def _coordinates(hits: dict, metadata: dict) -> np.ndarray:
        """Convert pixel channel/tick indexes to nominal positions in mm.

        Parameters
        ----------
        hits : dict
            Upstream hit cloud in ``(py, pz, time)`` order.
        metadata : dict
            Per-volume pixel geometry copied by the PIMM label converter.

        Returns
        -------
        np.ndarray
            Detector ``(x, y, z)`` coordinates, one row per hit.
        """
        if hits["readout_type"] != "pixel":
            raise ValueError("PIMM 3D parsers require pixel hits; wire hits are 2D.")
        geometry = metadata.get("pixel_geometry")
        if geometry is None or metadata.get("hit_x_from") != "nominal":
            raise ValueError(
                "PIMM pixel input requires nominal pixel_geometry metadata."
            )
        if metadata.get("hit_energy") != "charge":
            raise ValueError("PIMM tensor input requires hit_energy=charge.")
        from pimm_data import pixel_hits_to_mm

        # Millions of hits share a few thousand bins. Project each bin once
        # per plane using PIMM's separable nominal pixel transform.
        coords = np.asarray(hits["coord"])
        planes = np.asarray(hits["plane_id"]).reshape(-1)
        count = len(hits["planes"])
        if (
            len(planes) < 65536
            or coords.shape != (len(planes), 3)
            or not np.issubdtype(planes.dtype, np.integer)
            or not count
        ):
            return pixel_hits_to_mm(hits, geometry)

        low, high = coords.min(), coords.max()
        if not -(2**31) <= low <= high < 2**31:
            return pixel_hits_to_mm(hits, geometry)
        first, size = int(low), int(high) - int(low) + 1
        if size * count > len(planes) // 4:
            return pixel_hits_to_mm(hits, geometry)

        bins = np.arange(first, first + size)
        grid = dict(
            hits,
            coord=np.tile(bins, count)[:, None].repeat(3, axis=1),
            plane_id=np.repeat(np.arange(count), size),
        )
        centres = pixel_hits_to_mm(grid, geometry).reshape(count, size, 3)
        xyz = gather_centres(coords, planes, centres, first)
        if xyz is not None:
            return xyz
        return pixel_hits_to_mm(hits, geometry)

    @staticmethod
    def _particle_labels(
        event: dict, interactions: dict, shapes: np.ndarray
    ) -> dict[str, np.ndarray]:
        """Build compact truth labels using upstream particle-table rows.

        Parameters
        ----------
        event : dict
            Prepared image and upstream particle table.
        interactions : dict
            Upstream interaction truth, including vertices in mm.
        shapes : np.ndarray
            SPINE semantic class of each fragment row.

        Returns
        -------
        dict
            Particle sidecar used by fragment and graph supervision.
        """
        table, meta = event["columns"], event["meta"]
        rows = np.arange(len(table["parent"]))
        host = table["fragment_instance"]
        valid = (host >= 0) & (host < len(rows))
        interaction = np.full(len(rows), -1, dtype=np.int64)
        pid = np.full(len(rows), -1, dtype=np.int64)
        primary = np.full(len(rows), -1, dtype=np.int64)
        interaction[valid] = table["interaction"][host[valid]]
        pid[valid] = [
            PDG_TO_PID.get(abs(int(p)), -1) for p in table["pdg"][host[valid]]
        ]
        primary[valid] = table["is_primary"][host[valid]]
        vertices = np.full((len(rows), 3), np.nan)
        if "vertex" in interactions:
            known = (interaction >= 0) & (interaction < len(interactions["vertex"]))
            vertices[known] = interactions["vertex"][interaction[known]]
        return {
            "particle": rows,
            "group": host.copy(),
            "ancestor": table["ancestor"].copy(),
            "interaction": interaction,
            "nu": np.full(len(rows), -1),
            "pid": pid,
            "group_primary": np.where(valid, rows == host, -1),
            "interaction_primary": primary,
            "vertex": (vertices / 10.0 - meta.lower) / meta.size,
            "momentum": np.linalg.norm(table["start_mom"][:, :3], axis=1),
            "energy_init": table["start_mom"][:, 3].copy(),
            "shape": shapes,
        }

    def endpoints(self, trees: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        """Return optionally time-projected endpoints; missing values remain NaN.

        Parameters
        ----------
        trees : dict
            Nested PIMM event products.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Start/end positions in mm and times in ns. Non-track ends repeat
            their starts. No truth-deposit or creation-point fallback is used.
        """
        event = self.prepare(trees)
        starts, ends = (
            self.project_endpoints(event["columns"][key], trees["pimm"]["metadata"])
            for key in ("first_pos", "last_pos")
        )
        ends[event["labels"]["shape"] != 1] = starts[event["labels"]["shape"] != 1]
        starts[~np.isfinite(starts)] = np.nan
        ends[~np.isfinite(ends)] = np.nan
        return starts, ends

    def project_endpoints(self, positions: np.ndarray, metadata: dict) -> np.ndarray:
        """Optionally project physical endpoints into nominal drift coordinates.

        Parameters
        ----------
        positions : np.ndarray
            (N, 4) Physical positions in mm and collected-step times in ns.
        metadata : dict
            Pixel geometry used to interpret the nominal hit coordinates.

        Returns
        -------
        np.ndarray
            Copied positions with ``x -= drift_direction * velocity * t / 1000``
            when enabled. Times are unchanged. Missing times or endpoints not
            uniquely inside one volume's closed x interval yield NaN positions.
            The hit transform already subtracts ``reference_tick``; subtracting
            that reference again here would introduce another time offset.
        """
        result = np.array(positions, dtype=float, copy=True)
        if not self.correct_endpoint_times:
            return result

        # Choose the drift volume using physical x, before shifting either end.
        geometry = metadata["pixel_geometry"]
        fields = ("x_min_mm", "x_max_mm", "drift_direction", "drift_velocity_mm_us")
        bounds = np.array([[g.get(key, np.nan) for key in fields] for g in geometry])
        if (
            len(bounds) == 0
            or not np.isfinite(bounds).all()
            or np.any(bounds[:, 0] >= bounds[:, 1])
            or np.any(np.abs(bounds[:, 2]) != 1)
            or np.any(bounds[:, 3] <= 0)
        ):
            raise ValueError(
                "Endpoint time correction requires valid pixel drift bounds and velocity."
            )

        inside = (positions[:, :1] >= bounds[:, 0]) & (positions[:, :1] <= bounds[:, 1])
        valid = np.isfinite(positions).all(axis=1) & (inside.sum(axis=1) == 1)
        volume = np.argmax(inside, axis=1)
        result[valid, 0] -= (
            bounds[volume[valid], 2]
            * bounds[volume[valid], 3]
            * positions[valid, 3]
            / 1000.0
        )

        # Do not manufacture targets for ambiguous cathode points or absent times.
        result[~valid, :3] = np.nan
        return result

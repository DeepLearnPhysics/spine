"""Particle truth, coordinate labels, genealogy and PPN targets."""

from __future__ import annotations

from typing import Any

import numpy as np

from spine.data import EdgeIndexData, Meta, ObjectListData, Particle, TensorData

from .base import PIMMParserBase, _shape

__all__ = [
    "PIMMParticleParser",
    "PIMMParticlePointsParser",
    "PIMMParticleCoordsParser",
    "PIMMParticleGraphParser",
]


class PIMMParticleParser(PIMMParserBase):
    """Translate the full stored particle table, preserving event-local IDs."""

    name = "particle"

    def __call__(self, trees: dict[str, Any]) -> ObjectListData:
        """Return SPINE particle truth in voxel units with MeV kinematics.

        Parameters
        ----------
        trees : dict[str, Any]
            Raw event products returned by PIMMReader.

        Returns
        -------
        ObjectListData
            Complete stored particle table in voxel units with MeV kinematics.
        """
        # Reuse the same grid and overlap winners as the input tensor.
        event = self.prepare(trees)
        table = event["columns"]
        particles = []

        # Hit charge is not a deposited-energy measurement. PIMM's label table
        # does not provide per-fragment deposited energy; leave its NaN sentinel.
        fragments = event["fragment"]
        event_counts = np.bincount(
            fragments[fragments >= 0], minlength=len(table["parent"])
        )

        starts, ends = self.endpoints(trees)

        # Build adjacency once, preserving ascending child IDs and excluding
        # self-parent roots. Scanning the parent array per row is quadratic.
        children = [[] for _ in table["parent"]]
        for child, parent in enumerate(table["parent"]):
            if 0 <= parent < len(children) and child != parent:
                children[parent].append(child)

        # Apply common geometry operations to whole columns, before creating
        # objects. Populate final fields in the constructor rather than setting
        # defaults and then normalizing the same arrays again through setters.
        positions = {
            target: (
                (source[:, :3] / 10.0 - event["meta"].lower) / event["meta"].size
            ).astype(self.ftype)
            for source, target in (
                (table["start_pos"], "position"),
                (table["end_pos"], "end_position"),
                (starts, "first_step"),
                (ends, "last_step"),
            )
        }
        # Preserve the full table so PPN and cluster references remain valid.
        for row in range(len(table["parent"])):
            particle = Particle(
                id=row,
                parent_id=int(table["parent"][row]),
                group_id=int(table["fragment_instance"][row]),
                interaction_id=int(event["labels"]["interaction"][row]),
                track_id=int(table["track_id"][row]),
                pdg_code=int(table["pdg"][row]),
                shape=int(event["labels"]["shape"][row]),
                energy_init=float(table["start_mom"][row, 3]),
                momentum=table["start_mom"][row, :3].copy(),
                pid=int(event["labels"]["pid"][row]),
                group_primary=int(event["labels"]["group_primary"][row]),
                interaction_primary=int(event["labels"]["interaction_primary"][row]),
                ancestor_position=event["labels"]["vertex"][row].astype(self.ftype),
                children_id=np.asarray(children[row], dtype=np.int32),
                end_momentum=table["end_mom"][row, :3].copy(),
                units="px",
                t=float(table["start_pos"][row, 3]),
                end_t=float(table["end_pos"][row, 3]),
                first_step_t=float(starts[row, 3]),
                last_step_t=float(ends[row, 3]),
                num_voxels=int(event_counts[row]),
                **{name: value[row].copy() for name, value in positions.items()},
                **self._ancestry_fields(row, table, event["meta"]),
            )

            particles.append(particle)
        return ObjectListData(particles, Particle())

    def _ancestry_fields(
        self, row: int, table: dict[str, np.ndarray], meta: Meta
    ) -> dict[str, Any]:
        """Return available genealogy without dereferencing missing links.

        Parameters
        ----------
        row : int
            Event-local table row.
        table : dict[str, np.ndarray]
            Particle columns with normalized relationships.
        meta : Meta
            Shared detector transform in centimetres.

        Returns
        -------
        dict
            Constructor fields for available parent and ancestor information.
        """
        fields = {"parent_pdg_code": int(table["parent_pdg"][row])}
        # Missing links must never index the last particle through -1.
        for relation in ("parent", "ancestor"):
            relative = int(table[relation][row])
            if relative >= 0:
                fields[relation + "_track_id"] = int(table["track_id"][relative])
                fields[relation + "_pdg_code"] = int(table["pdg"][relative])
                fields[relation + "_t"] = float(table["start_pos"][relative, 3])
        parent = int(table["parent"][row])
        if parent >= 0:
            fields["parent_position"] = (
                (table["start_pos"][parent, :3] / 10.0 - meta.lower) / meta.size
            ).astype(self.ftype)
        if "parent_track_id" in table:
            fields["parent_track_id"] = int(table["parent_track_id"][row])
            fields["parent_pdg_code"] = int(table["geant4_parent_pdg"][row])
        return fields


class PIMMParticlePointsParser(PIMMParserBase):
    """PPN instance starts and track ends from collected-step kinematics."""

    name = "particle_points"

    def __call__(self, trees: dict[str, Any]) -> TensorData:
        """Omit unknown, LE, nonfinite and out-of-image endpoints.

        Parameters
        ----------
        trees : dict[str, Any]
            Raw event products returned by PIMMReader.

        Returns
        -------
        TensorData
            Instance starts and track ends with shape, particle and endpoint labels.
        """
        # Reuse the same grid and overlap winners as the input tensor.
        event = self.prepare(trees)
        table, meta = event["columns"], event["meta"]
        rows = []
        endpoints = {
            key: self.project_endpoints(table[key], trees["pimm"]["metadata"])
            for key in ("first_pos", "last_pos")
        }

        # Only instances represented in the voxel image can provide targets.
        for row in np.unique(event["instance"][event["instance"] >= 0]):
            shape = int(_shape(table["instance_sem_type"][row]))
            if shape not in (0, 1, 2, 3) or abs(table["pdg"][row]) > 1000000000:
                continue
            for endpoint, key in enumerate(
                ("first_pos", "last_pos") if shape == 1 else ("first_pos",)
            ):
                point = (endpoints[key][row, :3] / 10.0 - meta.lower) / meta.size
                if (
                    np.isfinite(point).all()
                    and np.all(point >= 0)
                    and np.all(point < meta.count)
                ):
                    rows.append([*point, shape, row, endpoint])

        # Preserve a stable six-column layout even when no endpoints survive.
        data = np.asarray(rows, dtype=self.ftype).reshape(-1, 6)
        return TensorData(
            coords=data[:, :3],
            features=data[:, 3:],
            meta=meta,
            coordinate_groups={"point": (0, 1, 2)},
            feature_fields={"shape": (0,), "particle": (1,), "endpoint": (2,)},
            index_cols=np.array([1]),
            index_shifts=np.array([len(table["parent"])]),
        )


class PIMMParticleCoordsParser(PIMMParserBase):
    """One pair of collected-step endpoints per stored particle-table row.

    Stored collected-step endpoints optionally receive the nominal drift-time
    projection controlled by ``correct_endpoint_times``. Missing
    coordinates and times remain NaN; no deposit-based approximation or
    creation/destruction positions are substituted. Non-track ends repeat starts.
    """

    name = "particle_coords"

    def __call__(self, trees: dict[str, Any]) -> TensorData:
        """Return aligned start/end coordinates and time/shape features.

        Parameters
        ----------
        trees : dict[str, Any]
            Projected native event products.

        Returns
        -------
        TensorData
            Six coordinate columns and two features, with one row per particle.
            Stored kinematic times remain in nanoseconds.
        """
        event = self.prepare(trees)
        meta = event["meta"]
        starts, ends = self.endpoints(trees)
        shapes = event["labels"]["shape"]
        coords = np.column_stack(
            (
                (starts[:, :3] / 10.0 - meta.lower) / meta.size,
                (ends[:, :3] / 10.0 - meta.lower) / meta.size,
            )
        )
        coords[~np.isfinite(coords)] = np.nan
        return TensorData(
            coords=coords.astype(self.ftype),
            features=np.column_stack((starts[:, 3], shapes)).astype(self.ftype),
            meta=meta,
            coordinate_groups={"start": (0, 1, 2), "end": (3, 4, 5)},
            feature_fields={"time": (0,), "shape": (1,)},
        )


class PIMMParticleGraphParser(PIMMParserBase):
    """Directed stored-parent links in the event-local particle namespace.

    Truth construction contracts invisible rows and groups using this graph.
    Retain every stored link so contraction can recover visible descendants.
    """

    name = "particle_graph"

    def __call__(self, trees: dict[str, Any]) -> EdgeIndexData:
        """Return parent-to-child edges, excluding roots and missing parents.

        Parameters
        ----------
        trees : dict[str, Any]
            Projected native event products.

        Returns
        -------
        EdgeIndexData
            Directed edges with a span equal to the full particle-table length.
        """
        table = self.prepare(trees)["columns"]
        parents = table["parent"]
        children = np.arange(len(parents))
        valid = (parents >= 0) & (parents != children)
        return EdgeIndexData(
            features=np.stack((parents[valid], children[valid])), span=len(children)
        )

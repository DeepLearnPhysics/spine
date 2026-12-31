"""Classes in charge of constructing Particle objects."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.special import softmax

from spine.cluster.topology import filter_invalid_nodes
from spine.constants import DELTA_SHP, MICHL_SHP, TRACK_SHP
from spine.data import ClusterLabelData, EdgeIndexData
from spine.data.out import RecoParticle, TruthParticle

from .base import BuilderBase

__all__ = ["ParticleBuilder"]


class ParticleBuilder(BuilderBase):
    """Builds reconstructed and truth particles.

    It takes the raw output of the reconstruction chain, extracts the
    necessary information and builds :class:`RecoParticle` and
    :class:`TruthParticle` objects from it.
    """

    # Builder name
    name = "particle"

    # Types of objects constructed by the builder
    _reco_type = RecoParticle
    _truth_type = TruthParticle

    # Necessary/optional data products to build a reconstructed object
    _build_reco_keys = (
        ("particle_clusts", True),
        ("particle_shapes", True),
        ("particle_start_points", True),
        ("particle_end_points", True),
        ("particle_group_pred", True),
        ("particle_node_type_pred", True),
        ("particle_node_primary_pred", True),
        ("particle_node_orient_pred", False),
        ("reco_fragments", False),
        *BuilderBase._build_reco_keys,
    )

    # Necessary/optional data products to build a truth object
    _build_truth_keys = (
        ("particles", False),
        ("graph_label", False),
        ("truth_fragments", False),
        *BuilderBase._build_truth_keys,
    )

    # Necessary/optional data products to load a reconstructed object
    _load_reco_keys = (
        ("reco_particles", True),
        ("reco_fragments", False),
        *BuilderBase._load_reco_keys,
    )

    # Necessary/optional data products to load a truth object
    _load_truth_keys = (
        ("truth_particles", True),
        ("truth_fragments", False),
        *BuilderBase._load_truth_keys,
    )

    def build_reco(self, data: dict[str, Any]) -> list[RecoParticle]:
        """Builds :class:`RecoParticle` objects from the full chain output.

        Parameters
        ----------
        data : dict
            Dictionary of data products
        """
        return self._build_reco(**data)

    def _build_reco(
        self,
        points: np.ndarray,
        depositions: np.ndarray,
        particle_clusts: list[np.ndarray],
        particle_shapes: np.ndarray,
        particle_start_points: np.ndarray,
        particle_end_points: np.ndarray,
        particle_group_pred: np.ndarray,
        particle_node_type_pred: np.ndarray,
        particle_node_primary_pred: np.ndarray,
        particle_node_orient_pred: np.ndarray | None = None,
        depositions_q: np.ndarray | None = None,
        sources: np.ndarray | None = None,
        orig_index: np.ndarray | None = None,
        reco_fragments: list[Any] | None = None,
    ) -> list[RecoParticle]:
        """Builds :class:`RecoParticle` objects from the full chain output.

        Parameters
        ----------
        points : np.ndarray
            (N, 3) Set of deposition coordinates in the image
        depositions : np.ndarray
            (N) Set of deposition values
        particle_clusts : List[np.ndarray]
            (P) List of indexes, each corresponding to a particle instance
        particle_shapes : np.ndarray
            (P) List of particle shapes (shower, track, etc.)
        particle_start_points : np.ndarray
            (P, 3) List of particle start point coordinates
        particle_end_points : np.ndarray
            (P, 3) List of particle end point coordinates
        particle_group_pred : np.ndarray
            (P) Interaction group each particle belongs to
        particle_node_type_pred : np.ndarray
            (P, N_c) Particle identification logits
        particle_node_primary_pred : np.ndarray
            (P, 2) Particle primary classification logits
        particle_node_orient_pred : np.ndarray, optional
            (P, 2) Particle orientation classification logits
        depositions_q : np.ndarray, optional
            (N) Set of input charge values
        sources : np.ndarray, optional
            (N, 2) Tensor which contains the module/tpc information
        orig_index : np.ndarray, optional
            (N) Tensor which contains the indexes in the original
            point cloud (before any filtering or deghosting)
        reco_fragments : List[RecoFragment], optional
            (F) List of reconstructed fragments

        Returns
        -------
        List[RecoParticle]
            List of constructed reconstructed particle instances
        """
        # Reconstructed objects always expose charge. In an uncalibrated chain
        # it is identical to the preferred deposition representation.
        charge = depositions if depositions_q is None else depositions_q

        # Convert the logits to softmax scores and the scores to a prediction
        pid_scores = softmax(particle_node_type_pred, axis=1)
        primary_scores = softmax(particle_node_primary_pred, axis=1)
        pid_pred = np.argmax(pid_scores, axis=1)
        primary_pred = np.argmax(primary_scores, axis=1)
        orient_pred = None
        if particle_node_orient_pred is not None:
            orient_pred = np.argmax(particle_node_orient_pred, axis=1)

        # Prepare fragment associations, if they were built
        particle_ids = np.empty(0, dtype=np.int64)
        if reco_fragments is not None:
            particle_ids = np.array([frag.particle_id for frag in reco_fragments])
            particle_ids = np.unique(particle_ids, return_inverse=True)[-1]

        # Loop over the particle instances
        reco_particles = []
        for i, index in enumerate(particle_clusts):
            # Initialize
            particle = RecoParticle(
                id=i,
                interaction_id=particle_group_pred[i],
                shape=particle_shapes[i],
                index=index,
                points=points[index],
                depositions=depositions[index],
                depositions_q=charge[index],
                pid=pid_pred[i],
                primary_scores=primary_scores[i],
                primary_logits=particle_node_primary_pred[i].astype(np.float32),
                is_primary=bool(primary_pred[i]),
            )

            # Pad absent PID classes with zero probability.
            particle.pid_scores[: len(pid_scores[i])] = pid_scores[i]
            particle.pid_scores[len(pid_scores[i]) :] = 0.0

            particle.pid_logits[: len(pid_scores[i])] = particle_node_type_pred[i]
            particle.pid_logits[len(pid_scores[i]) :] = -np.inf

            # Set the end points
            particle.start_point = particle_start_points[i]
            if particle.shape == TRACK_SHP:
                particle.end_point = particle_end_points[i]

                # If the orientation prediction is provided, use it
                if particle_node_orient_pred is not None:
                    particle.orient_logits[:] = particle_node_orient_pred[i]
                if orient_pred is not None and not orient_pred[i]:
                    particle.start_point, particle.end_point = (
                        particle.end_point,
                        particle.start_point,
                    )

            # Add optional arguments
            if sources is not None:
                particle.sources = sources[index]

            # If the original indexes are provided, use them
            if orig_index is not None:
                particle.orig_index = orig_index[index]

            # Build fragment associations, if available
            if reco_fragments is not None:
                fragment_ids = np.where(particle_ids == i)[0]
                particle.fragments = [reco_fragments[j] for j in fragment_ids]
                particle.fragment_ids = fragment_ids
                for frag in particle.fragments:
                    frag.particle_id = i
                    frag.interaction_id = particle.interaction_id

            # Append
            reco_particles.append(particle)

        return reco_particles

    def build_truth(self, data: dict[str, Any]) -> list[TruthParticle]:
        """Builds :class:`TruthParticle` objects from the full chain output.

        Parameters
        ----------
        data : dict
            Dictionary of data products
        """
        return self._build_truth(**data)

    def _build_truth(
        self,
        particles: list[Any],
        label_tensor: ClusterLabelData,
        points_label: np.ndarray,
        depositions_label: np.ndarray,
        depositions_q_label: np.ndarray | None = None,
        label_adapt_tensor: ClusterLabelData | None = None,
        points: np.ndarray | None = None,
        depositions: np.ndarray | None = None,
        label_g4_tensor: ClusterLabelData | None = None,
        points_g4: np.ndarray | None = None,
        depositions_g4: np.ndarray | None = None,
        sources_label: np.ndarray | None = None,
        sources: np.ndarray | None = None,
        orig_index_label: np.ndarray | None = None,
        graph_label: EdgeIndexData | np.ndarray | None = None,
        truth_fragments: list[Any] | None = None,
    ) -> list[TruthParticle]:
        """Builds :class:`TruthParticle` objects from the full chain output.

        Parameters
        ----------
        particles : List[Particle]
            List of true particles
        label_tensor : ClusterLabelData
            Structured cluster labels for each deposition
        points_label : np.ndarray
            (N', 3) Set of deposition coordinates in the label image (identical
            for pixel TPCs, different if deghosting is involved)
        depositions_label : np.ndarray
            (N') Set of true deposition values in MeV
        depositions_q_label : np.ndarray, optional
            (N') Set of true deposition values in ADC, if relevant
        label_adapt_tensor : ClusterLabelData, optional
            Structured cluster labels adapted to the semantic segmentation
            prediction
        points : np.ndarray, optional
            (N, 3) Set of deposition coordinates in the image
        depositions : np.ndarray, optional
            (N) Set of deposition values
        label_g4_tensor : ClusterLabelData, optional
            Structured cluster labels for each deposition
            in the Geant4 image (before the detector simulation)
        points_g4 : np.ndarray, optional
            (N'', 3) Set of deposition coordinates in the Geant4 image
        depositions_g4 : np.ndarray, optional
            (N'') Set of deposition values in the Geant4 image
        sources_label : np.ndarray, optional
            (N', 2) Tensor which contains the label module/tpc information
        sources : np.ndarray, optional
            (N, 2) Tensor which contains the module/tpc information
        orig_index_label : np.ndarray, optional
            (N') Tensor which contains the indexes in the original
            point cloud (before any filtering or deghosting)
        graph_label : np.ndarray, optional
            (E, 2) Parentage relations in the set of particles
        truth_fragments : List[TruthFragment], optional
            (F) List of true fragments

        Returns
        -------
        List[TruthParticle]
            List of restored true particle instances
        """
        # Fetch the group ID of each of the particles
        group_ids = np.array([p.group_id for p in particles], dtype=int)

        # Fetch the physical-primary labels and the particle IDs which own
        # retained voxels. A physical primary may be invisible, in which case
        # geometry is delegated to a visible representative below without
        # promoting it to a primary-training target.
        primary_ids = None
        if label_tensor.particles is not None:
            try:
                primary_ids = np.asarray(
                    label_tensor.particle_field("group_primary"), dtype=int
                )
            except KeyError:
                pass
        if primary_ids is None:
            particle_primary_ids = np.array(
                [p.group_primary for p in particles], dtype=int
            )
            if np.any(particle_primary_ids > -1):
                primary_ids = particle_primary_ids
        # Mark visible fragments once, ignoring unassigned voxels.
        ids = label_tensor.particle_indexes
        visible = np.zeros(len(particles), dtype=bool)
        valid = (ids >= 0) & (ids < len(particles))
        visible[ids[valid].astype(int)] = True

        # Prepare fragment associations, if they were built
        fragment_group_ids = np.empty(0, dtype=np.int64)
        if truth_fragments is not None:
            fragment_group_ids = np.array(
                [frag.orig_group_id for frag in truth_fragments]
            )

        # Loop over the true *visible* particle instance groups
        truth_particles = []
        # Index each table once. Only the original label tensor determines
        # which particles exist, even when an auxiliary view has extra IDs.
        groups = self._group_indexes(label_tensor.group_ids)
        members = self._group_indexes(group_ids)
        if label_adapt_tensor is not None:
            adapted = self._group_indexes(label_adapt_tensor.group_ids)
        if label_g4_tensor is not None:
            geant4 = self._group_indexes(label_g4_tensor.group_ids)

        valid_group_ids = np.asarray(list(groups), dtype=int)
        for i, group_id in enumerate(valid_group_ids):
            # Load the MC particle information
            if group_id >= len(particles):
                raise ValueError("Invalid group ID, cannot build true particle.")
            particle = TruthParticle(
                **particles[group_id].as_dict(include_derived=False)
            )
            if particle.id != group_id:
                raise ValueError("The ordering of the true particles is wrong.")

            # Identify the retained primary fragment in the group. This is used
            # for reconstruction-facing geometry, while the group progenitor
            # above continues to provide genealogy and physics metadata.
            group_index = members.get(group_id, np.empty(0, dtype=np.int32))
            representative_id = self._truth_group_representative(
                particles, group_index, primary_ids, visible
            )

            # Override the index of the particle and its group, but preserve it
            particle.orig_id = group_id
            particle.orig_group_id = group_id
            particle.orig_parent_id = particle.parent_id
            particle.orig_interaction_id = particle.interaction_id
            particle.orig_children_id = particle.children_id

            particle.id = i
            particle.group_id = i
            particle.parent_id = i
            particle.children_id = np.empty(0, dtype=particle.orig_children_id.dtype)

            # Override the reconstruction-facing attributes with those of the
            # representative fragment, keeping them mutually consistent.
            if representative_id is not None:
                representative = particles[representative_id]
                # Michel and delta shapes describe the origin of the group,
                # even when an empty progenitor delegates visible geometry to
                # a daughter fragment. Other groups take the representative's
                # retained semantic shape.
                if particle.shape not in (MICHL_SHP, DELTA_SHP):
                    particle.shape = representative.shape
                particle.group_primary = 1
                particle.first_step = np.copy(representative.first_step)
                particle.first_step_t = representative.first_step_t
                particle.start_point = np.copy(representative.first_step)
                if particle.shape == TRACK_SHP:
                    particle.last_step = np.copy(representative.last_step)
                    particle.last_step_t = representative.last_step_t
                    particle.end_point = np.copy(representative.last_step)
            else:
                particle.is_valid = False
                particle.first_step = np.full(3, np.nan, dtype=np.float32)
                particle.first_step_t = np.nan
                particle.start_point = np.full(3, np.nan, dtype=np.float32)

            # Sum the deposits from every fragment in the truth group.
            particle.energy_deposit = 0.0
            for j in group_index:
                particle.energy_deposit += particles[j].energy_deposit

            # Update the attributes shared between reconstructed and true
            particle.length = particle.distance_travel
            particle.is_primary = bool(particle.interaction_primary > 0)

            # Update the particle with its long-form attributes
            index = groups[group_id]
            particle.index = index
            particle.points = points_label[index]
            particle.depositions = depositions_label[index]
            if depositions_q_label is not None:
                particle.depositions_q = depositions_q_label[index]
            if sources_label is not None:
                particle.sources = sources_label[index]
            if orig_index_label is not None:
                particle.orig_index = orig_index_label[index]

            if label_adapt_tensor is not None:
                if points is None or depositions is None:
                    raise ValueError(
                        "Points and depositions must be provided to build "
                        "adapted truth particles."
                    )
                index_adapt = adapted.get(group_id, np.empty(0, dtype=np.int32))
                particle.index_adapt = index_adapt
                particle.points_adapt = points[index_adapt]
                particle.depositions_adapt = depositions[index_adapt]
                if sources is not None:
                    particle.sources_adapt = sources[index_adapt]

            if label_g4_tensor is not None:
                if points_g4 is None or depositions_g4 is None:
                    raise ValueError(
                        "Geant4 points and depositions must be provided if "
                        "label_g4_tensor is given."
                    )
                index_g4 = geant4.get(group_id, np.empty(0, dtype=np.int32))
                particle.index_g4 = index_g4
                particle.points_g4 = points_g4[index_g4]
                particle.depositions_g4 = depositions_g4[index_g4]

            # Build fragment associations, if available
            if truth_fragments is not None:
                fragment_ids = np.where(fragment_group_ids == group_id)[0].astype(
                    np.int32, copy=False
                )
                particle.fragments = [truth_fragments[j] for j in fragment_ids]
                particle.fragment_ids = fragment_ids
                for frag in particle.fragments:
                    frag.particle_id = i

            # Append
            truth_particles.append(particle)

        # If the parentage relations of non-empty particles are available,
        # use them to assign parent/children IDs in the new particle set
        if graph_label is not None:
            if isinstance(graph_label, EdgeIndexData):
                graph_label = graph_label.index_t

            # Narrow down the list of edges to those connecting visible particles
            edge_index = graph_label
            inval = set(np.unique(graph_label)).difference(set(valid_group_ids))
            if len(inval) > 0:
                invalid_nodes = np.fromiter(inval, dtype=np.int64)
                edge_index = filter_invalid_nodes(graph_label, invalid_nodes)

            # Use the remaining edges to build parentage relations
            mapping = {group_id: i for i, group_id in enumerate(valid_group_ids)}
            for source, target in edge_index:
                parent = truth_particles[mapping[source]]
                child = truth_particles[mapping[target]]

                child.parent_id = parent.id
                parent.children_id = np.concatenate(
                    [parent.children_id, np.asarray([child.id], dtype=np.int32)]
                )

        return truth_particles

    def load_reco(self, data: dict[str, Any]) -> list[RecoParticle]:
        """Construct :class:`RecoParticle` objects from their stored versions.

        Parameters
        ----------
        data : dict
            Dictionary of data products
        """
        return self._load_reco(**data)

    def _load_reco(
        self,
        reco_particles: list[RecoParticle],
        points: np.ndarray | None = None,
        depositions: np.ndarray | None = None,
        depositions_q: np.ndarray | None = None,
        sources: np.ndarray | None = None,
        reco_fragments: list[Any] | None = None,
    ) -> list[RecoParticle]:
        """Construct :class:`RecoParticle` objects from their stored versions.

        Parameters
        ----------
        reco_particles : List[RecoParticle]
            (P) List of partial reconstructed particles
        points : np.ndarray, optional
            (N, 3) Set of deposition coordinates in the image
        depositions : np.ndarray, optional
            (N) Set of deposition values
        depositions_q : np.ndarray, optional
            (N) Set of input charge values
        sources : np.ndarray, optional
            (N, 2) Tensor which contains the module/tpc information
        reco_fragments : List[RecoFragment], optional
            (F) List of reconstructed fragments

        Returns
        -------
        List[RecoParticle]
            List of restored reconstructed particle instances
        """
        # Loop over the dictionaries
        for i, particle in enumerate(reco_particles):
            # Check that the particle ID checks out
            if particle.id != i:
                raise ValueError("The ordering of the stored particles is wrong.")

            # Update the particle with its long-form attributes
            if points is not None:
                if depositions is None:
                    raise ValueError(
                        "Depositions must be provided to load reco particles if "
                        "points are provided."
                    )
                particle.points = points[particle.index]
                particle.depositions = depositions[particle.index]
                # Older files may not contain a separate charge array. Restore
                # the pre-refactor behavior by falling back to depositions.
                charge = depositions if depositions_q is None else depositions_q
                particle.depositions_q = charge[particle.index]
                if sources is not None:
                    particle.sources = sources[particle.index]

            # Load the fragment associations, if available
            if reco_fragments is not None:
                particle.fragments = [reco_fragments[j] for j in particle.fragment_ids]

        return reco_particles

    def load_truth(self, data: dict[str, Any]) -> list[TruthParticle]:
        """Construct :class:`TruthParticle` objects from their stored versions.

        Parameters
        ----------
        data : dict
            Dictionary of data products
        """
        return self._load_truth(**data)

    def _load_truth(
        self,
        truth_particles: list[TruthParticle],
        points_label: np.ndarray | None = None,
        depositions_label: np.ndarray | None = None,
        depositions_q_label: np.ndarray | None = None,
        points: np.ndarray | None = None,
        depositions: np.ndarray | None = None,
        points_g4: np.ndarray | None = None,
        depositions_g4: np.ndarray | None = None,
        sources_label: np.ndarray | None = None,
        sources: np.ndarray | None = None,
        truth_fragments: list[Any] | None = None,
    ) -> list[TruthParticle]:
        """Construct :class:`TruthParticle` objects from their stored versions.

        Parameters
        ----------
        truth_particles : List[TruthParticle]
            (P) List of partial truth particles
        points_label : np.ndarray, optional
            (N', 3) Set of deposition coordinates in the label image (identical
            for pixel TPCs, different if deghosting is involved)
        depositions_label : np.ndarray, optional
            (N') Set of true deposition values in MeV
        depositions_q_label : np.ndarray, optional
            (N') Set of true deposition values in ADC, if relevant
        points : np.ndarray, optional
            (N, 3) Set of deposition coordinates in the image
        depositions : np.ndarray, optional
            (N) Set of deposition values
        points_g4 : np.ndarray, optional
            (N'', 3) Set of deposition coordinates in the Geant4 image
        depositions_g4 : np.ndarray, optional
            (N'') Set of deposition values in the Geant4 image
        sources_label : np.ndarray, optional
            (N', 2) Tensor which contains the label module/tpc information
        sources : np.ndarray, optional
            (N, 2) Tensor which contains the module/tpc information
        truth_fragments : List[TruthFragment], optional
            (F) List of true fragments

        Returns
        -------
        List[TruthParticle]
            List of restored true particle instances
        """
        # Loop over the dictionaries
        for i, particle in enumerate(truth_particles):
            # Check that the particle ID checks out
            if particle.id != i:
                raise ValueError("The ordering of the stored particles is wrong.")

            # Update the particle with its long-form attributes
            if points_label is not None:
                if depositions_label is None:
                    raise ValueError(
                        "Depositions must be provided to load truth particles if "
                        "label points are provided."
                    )
                particle.points = points_label[particle.index]
                particle.depositions = depositions_label[particle.index]
                if depositions_q_label is not None:
                    particle.depositions_q = depositions_q_label[particle.index]
                if sources_label is not None:
                    particle.sources = sources_label[particle.index]

            if points is not None:
                if depositions is None:
                    raise ValueError(
                        "Depositions must be provided to load adapted truth "
                        "particles if points are provided."
                    )
                particle.points_adapt = points[particle.index_adapt]
                particle.depositions_adapt = depositions[particle.index_adapt]
                if sources is not None:
                    particle.sources_adapt = sources[particle.index_adapt]

            if points_g4 is not None:
                if depositions_g4 is None:
                    raise ValueError(
                        "Depositions must be provided to load Geant4 truth "
                        "particles if points are provided."
                    )
                particle.points_g4 = points_g4[particle.index_g4]
                particle.depositions_g4 = depositions_g4[particle.index_g4]

            # Load the fragment associations, if available
            if truth_fragments is not None:
                particle.fragments = [truth_fragments[j] for j in particle.fragment_ids]

        return truth_particles

    @staticmethod
    def _group_indexes(labels: np.ndarray) -> dict[int, np.ndarray]:
        """Group row indexes by nonnegative particle group ID.

        Parameters
        ----------
        labels : np.ndarray
            One group ID per voxel or source particle.

        Returns
        -------
        dict
            Row indexes in input order, keyed by increasing group ID.
            Storage scales with the row count even for sparse IDs.
        """
        order = np.argsort(labels, kind="stable")
        ids, starts = np.unique(labels[order], return_index=True)
        rows = np.split(order.astype(np.int32), starts[1:])
        return {int(group): index for group, index in zip(ids, rows) if group >= 0}

    @staticmethod
    def _truth_group_representative(
        particles: list[Any],
        group_index: np.ndarray,
        primary_ids: np.ndarray | None,
        visible: np.ndarray,
    ) -> int | None:
        """Select the retained primary fragment which represents a truth group."""
        visible_index = group_index[visible[group_index]]
        if len(visible_index) == 0:
            return None

        # Prefer the physical primary when it is visible. If it is not, keep
        # the primary-training label untouched and select geometry separately.
        if primary_ids is not None:
            primary_index = visible_index[primary_ids[visible_index] == 1]
            if len(primary_index):
                visible_index = primary_index

        # Legacy label products may not carry primary information. Fall back to
        # the earliest retained fragment. Empty fragments cannot enter this set.
        first_step_times = np.array([particles[i].first_step_t for i in visible_index])
        return int(visible_index[np.argmin(first_step_times)])

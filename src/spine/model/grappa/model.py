"""GrapPA: Graph Neural Network for Particle Aggregation.

This module implements the GrapPA (Graph Particle Aggregation) architecture,
a graph neural network designed for clustering and grouping particle instances.

GrapPA learns to aggregate fragment-level features into particle-level clusters
through message passing and edge classification, enabling particle instance
segmentation and identification.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from numbers import Integral
from typing import Any, cast
from warnings import warn

import numpy as np
import torch

from spine.cluster.formation import form_clusters_batch
from spine.cluster.label import (
    get_cluster_label_batch,
    get_cluster_primary_label_batch,
)
from spine.constants import LOWES_SHP, TRACK_SHP
from spine.constants.factory import enum_factory
from spine.data import ClusterLabelBatch, EdgeIndexBatch, IndexBatch, TensorBatch
from spine.model.common.dbscan import DBSCAN
from spine.model.common.factories import final_factory
from spine.model.common.loss_balancing import LossBalancer, LossTerm
from spine.model.common.quality import ClusterOverlapCache
from spine.model.grappa.evaluation import (
    node_assignment_batch,
    node_assignment_score_batch,
)

from ..registry import ModelSpec
from .augment import (
    EdgeDropout,
    EdgeSelection,
    FeatureMask,
    FeatureNoise,
    NodeDropout,
    NodeSelection,
)
from .factories import (
    FeatureEncoder,
    GNNModel,
    edge_encoder_factory,
    edge_loss_factory,
    global_encoder_factory,
    global_loss_factory,
    gnn_model_factory,
    graph_factory,
    node_encoder_factory,
    node_loss_factory,
)
from .graph.base import GraphBase
from .graph.complete import CompleteGraph

__all__ = ["GrapPA", "GrapPALoss"]


class GrapPA(torch.nn.Module):
    """Graph Particle Aggregator (GrapPA) model.

    This class mostly acts as a wrapper that will hand the graph data
    to the underlying graph neural network (GNN).

    When trained standalone, this model must be provided with a cluster
    label tensor, allowing it to build a set of input clusters based on the
    label boundaries of the clusters and their semantic types.

    Typical configuration can look like this:

    .. code-block:: yaml

        model:
          name: grappa
          modules:
            grappa:
              nodes:
                <dictionary of arguments to specify the input type>
              graph:
                name: <name of the input graph type>
                <dictionary of arguments to specify the graph>
              node_encoder:
                name: <name of the type of node encoder>
                <dictionary of arguments to specify the node encoder>
              edge_encoder:
                name: <name of the type of edge encoder>
                <dictionary of arguments to specify the edge encoder>
              global_encoder:
                name: <name of the type of global encoder>
                <dictionary of arguments to specify the global encoder>
              gnn_model:
                name: <name of the type of backbone GNN feature extractor>
                <dictionary of arguments to specify the GNN>

    See configuration files prefixed with `grappa_` under the `config`
    directory for detailed examples of working configurations.

    See Also
    --------
    :class:`GrapPALoss`
    """

    def __init__(self, grappa: dict[str, Any]) -> None:
        """Initialize the GrapPA model.

        Parameters
        ----------
        grappa : dict
            Model configuration
        """
        # Initialize the parent class
        super().__init__()

        # Declare configuration-owned attributes up front. Besides making the
        # runtime state explicit, this keeps static analyzers from treating
        # assignments in the configuration helpers as ad hoc attributes.
        self.out_types = ("node", "edge", "global")
        self.gnn: GNNModel
        self.node_source: str
        self.node_type: list[int]
        self.node_min_size: int
        self.make_groups: bool
        self.grouping_method: str
        self.grouping_through_track: bool
        self.graph_constructor: GraphBase | None = None
        self.node_encoder: FeatureEncoder | None = None
        self.edge_encoder: FeatureEncoder | None = None
        self.global_encoder: FeatureEncoder | None = None
        self.dbscan: DBSCAN | None = None
        self.edge_dropout: EdgeDropout | None = None
        self.node_dropout: NodeDropout | None = None
        self.node_feature_mask: FeatureMask | None = None
        self.edge_feature_mask: FeatureMask | None = None
        self.node_feature_noise: FeatureNoise | None = None
        self.edge_feature_noise: FeatureNoise | None = None
        self.return_features = False
        self.node_pred_keys: list[str] = []
        self.edge_pred_keys: list[str] = []
        self.global_pred_keys: list[str] = []
        self.max_edge_count: int | None = None

        # Process the model configuration
        self.process_model_config(**grappa)

    def process_model_config(
        self,
        gnn_model: dict[str, Any],
        nodes: dict[str, Any] | None = None,
        graph: dict[str, Any] | None = None,
        node_encoder: dict[str, Any] | None = None,
        edge_encoder: dict[str, Any] | None = None,
        global_encoder: dict[str, Any] | None = None,
        dbscan: dict[str, Any] | None = None,
        augment: dict[str, Any] | None = None,
        max_edge_count: int | None = None,
        return_features: bool = False,
    ) -> None:
        """Process the top-level configuration block.

        This dispatches each block to its own configuration processor.

        Parameters
        ----------
        gnn_model : dict
            Underlying graph neural network configuration
        nodes : dict, optional
            Input node configuration
        graph : dict, optional
            Input graph configuration. ``group_by`` optionally names a cluster
            label field whose per-node majority IDs restrict edges to groups.
        node_encoder : dict, optional
            Node encoder configuration
        edge_encoder : dict, optional
            Edge encoder configuration
        global_encoder : dict, optional
            Global encoder configuration
        dbscan : dict, optional
            DBSCAN fragmentation configuration
        augment : dict, optional
            Training-only graph augmentation configuration. Accepts
            ``edge_dropout`` and ``node_dropout`` blocks.
        max_edge_count : int, optional
            Maximum number of edges retained for any batch entry. Entries
            above the limit keep their nodes but contribute no graph edges.
            This applies to both constructed and materialized graphs. The
            legacy ``graph.max_count`` option is routed here with a deprecation
            warning.
        return_features : bool, default False
            If `True`, the model will return the node/edge/global features
        """
        if nodes is None and (graph is not None or dbscan is not None):
            raise ValueError(
                "Must provide a `nodes` configuration when using GrapPA to "
                "build clusters/graphs on the fly."
            )

        # Construct the underlying graph neural network
        self.process_gnn_config(**gnn_model)

        # Preserve existing GrapPA configurations while moving the safety
        # policy out of the optional constructor-specific graph block.
        if graph is not None and graph.get("max_count") is not None:
            legacy_max_count = graph["max_count"]
            if max_edge_count is not None and max_edge_count != legacy_max_count:
                raise ValueError(
                    "Conflicting GrapPA `max_edge_count` and graph `max_count` "
                    "values."
                )
            warn(
                "GrapPA `graph.max_count` is deprecated; configure "
                "`max_edge_count` at the GrapPA level instead.",
                FutureWarning,
                stacklevel=2,
            )
            max_edge_count = legacy_max_count
            graph = dict(graph)
            del graph["max_count"]

        if max_edge_count is not None and (
            isinstance(max_edge_count, bool)
            or not isinstance(max_edge_count, Integral)
            or max_edge_count < 0
        ):
            raise ValueError("`max_edge_count` must be a nonnegative integer.")
        self.max_edge_count = None if max_edge_count is None else int(max_edge_count)

        # Process the node configuration
        self.process_node_config(**(nodes or {}))

        # Process the graph configuration
        self.graph_group_by: str | None = None
        if graph is not None:
            graph = dict(graph)
            self.graph_group_by = graph.pop("group_by", None)
            if self.graph_group_by is not None and (
                not isinstance(self.graph_group_by, str)
                or not self.graph_group_by.strip()
            ):
                raise ValueError("`graph.group_by` must be a nonempty field name.")
            self.graph_constructor = graph_factory(graph, self.node_type)

        # Process the encoder configurations
        if node_encoder is not None:
            self.node_encoder = node_encoder_factory(node_encoder)

        # Initialize edge encoder
        if edge_encoder is not None:
            self.edge_encoder = edge_encoder_factory(edge_encoder)

        # Initialize the global encoder
        if global_encoder is not None:
            self.global_encoder = global_encoder_factory(global_encoder)

        # Fail at construction time when a configured encoder cannot feed the
        # corresponding GNN input, rather than surfacing a matrix-shape error
        # in the first forward pass.
        self._validate_encoder_size("node", self.node_encoder)
        self._validate_encoder_size("edge", self.edge_encoder)
        self._validate_encoder_size("global", self.global_encoder)

        # Process the dbscan fragmenter configuration, if provided
        if dbscan is not None:
            self.process_dbscan_config(**dbscan)

        # Graph augmentations operate on both dynamically built and cached
        # products at their shared materialized boundary.
        if augment is not None:
            self.process_augment_config(**augment)

        if self.make_groups and not self.edge_pred_keys:
            raise ValueError("Building groups requires an edge prediction head.")

        # Store whether to return the features
        self.return_features = return_features

    def process_augment_config(
        self,
        edge_dropout: dict[str, Any] | None = None,
        node_dropout: dict[str, Any] | None = None,
        feature_mask: dict[str, dict[str, Any]] | None = None,
        feature_noise: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        """Process training-only graph augmentation options.

        Parameters
        ----------
        edge_dropout : dict, optional
            Random edge-dropout configuration. The ``probability`` entry is
            the chance of dropping a directed edge or reciprocal edge pair.
        node_dropout : dict, optional
            Random node-dropout configuration. Besides ``probability``, an
            optional ``group_by`` cluster-label field makes one shared decision
            for each physical node group.
        feature_mask : dict, optional
            Node and/or edge feature-mask blocks. Each accepts a masking
            ``probability``, optional ``columns``, ``granularity`` and
            ``fill_value``.
        feature_noise : dict, optional
            Node and/or edge Gaussian feature-noise blocks. Each accepts
            ``sigma``, optional ``columns``, ``granularity`` and ``mode``.
        """
        if edge_dropout is not None:
            self.edge_dropout = EdgeDropout(**edge_dropout)
        if node_dropout is not None:
            self.node_dropout = NodeDropout(**node_dropout)
        if feature_mask is not None:
            self._process_feature_augment(feature_mask, FeatureMask, "mask")
        if feature_noise is not None:
            self._process_feature_augment(feature_noise, FeatureNoise, "noise")

    def _process_feature_augment(
        self,
        config: dict[str, dict[str, Any]],
        constructor: type[FeatureMask] | type[FeatureNoise],
        name: str,
    ) -> None:
        """Construct node/edge instances of one feature augmentation.

        Parameters
        ----------
        config : dict
            Mapping from ``"node"`` and/or ``"edge"`` to constructor options.
        constructor : type
            :class:`FeatureMask` or :class:`FeatureNoise`.
        name : str
            Attribute suffix used to store the configured augmenter.
        """
        for target, target_config in config.items():
            if target not in ("node", "edge"):
                raise ValueError(
                    f"Feature augmentation target must be 'node' or 'edge', "
                    f"not `{target}`."
                )
            setattr(self, f"{target}_feature_{name}", constructor(**target_config))

    def process_node_config(
        self,
        source: str = "cluster",
        shapes: Sequence[int | str] | None = None,
        min_size: int = -1,
        make_groups: bool = False,
        grouping_method: str = "score",
        grouping_through_track: bool = False,
    ) -> None:
        """Process the node parameters of the model.

        Parameters
        ----------
        source : str, default 'cluster'
            Column name in the label tensor which contains the input cluster IDs
        shapes : sequence of int or str, optional
            Semantic types to include as nodes. If omitted, include every
            non-low-energy class.
        min_size : int, default -1
            Minimum number of voxels in a cluster to be included in the input
        make_groups : bool, default False
            Use edge predictions to build node groups
        grouping_method : str, default 'score'
            Algorithm used to build a node partition
        grouping_through_track : bool, default False
            If `True`, shower objects can only be connected to one track object
        """
        # Parse the node source
        source_aliases = {
            "clust": "cluster",
            "part": "particle",
            "inter": "interaction",
        }
        self.node_source = source_aliases.get(source, source)
        if self.node_source == "voxel" and min_size not in (-1, 1):
            raise ValueError("Voxel nodes are singletons; `min_size` must be -1 or 1.")

        # Interpret node type as list of shapes to cluster
        if shapes is None:
            self.node_type = list(range(LOWES_SHP))
        else:
            if isinstance(shapes, (str, bytes)) or np.isscalar(shapes):
                raise ValueError("Semantic classes should be provided as a list.")
            self.node_type = [
                enum_factory("shape", shape) if isinstance(shape, str) else int(shape)
                for shape in shapes
            ]

        if grouping_method not in ("score", "threshold"):
            raise ValueError(
                f"Grouping method not recognized: {grouping_method}. "
                "Must be one of ('score', 'threshold')."
            )
        if grouping_through_track and grouping_method != "score":
            raise ValueError(
                "Track-restricted grouping is only supported by the "
                "`score` grouping method."
            )

        # Store the node parameters
        self.node_min_size = min_size
        self.make_groups = make_groups
        self.grouping_method = grouping_method
        self.grouping_through_track = grouping_through_track

    def _validate_encoder_size(
        self,
        prefix: str,
        encoder: FeatureEncoder | None,
    ) -> None:
        """Check that a configured encoder matches its GNN input width.

        Parameters
        ----------
        prefix : str
            Feature family, one of ``"node"``, ``"edge"`` or ``"global"``.
        encoder : FeatureEncoder, optional
            Configured encoder for that feature family.

        Raises
        ------
        ValueError
            If the encoder output width differs from the GNN input width.
        """
        if encoder is None:
            return

        expected_size = getattr(self.gnn, f"{prefix}_feats")
        if encoder.feature_size != expected_size:
            raise ValueError(
                f"The {prefix} encoder produces {encoder.feature_size} features, "
                f"but the GNN expects {expected_size}."
            )

    def process_gnn_config(
        self,
        node_pred: int | dict[str, Any] | None = None,
        edge_pred: int | dict[str, Any] | None = None,
        global_pred: int | dict[str, Any] | None = None,
        **gnn_model: Any,
    ) -> None:
        """Process the GNN backbone structure and the output layers.

        Parameters
        ----------
        node_pred : Union[int, dict], optional
            Number of node predictions. If there are multiple node predictions,
            provide a (key, value) pair for each type of prediction
        edge_pred : Union[int, dict], optional
            Number of edge predictions. If there are multiple edge predictions,
            provide a (key, value) pair for each type of prediction
        global_pred : Union[int, dict], optional
            Number of global predictions. If there are multiple global predictions,
            provide a (key, value) pair for each type of prediction
        **gnn_model : dict
            Parameters used to initialize the GNN backbone.
        """
        # Initialize the GNN backbone
        self.gnn = gnn_model_factory(
            gnn_model,
            node_pred is not None,
            edge_pred is not None,
            global_pred is not None,
        )

        self.process_final_config(node_pred, "node")
        self.process_final_config(edge_pred, "edge")
        self.process_final_config(global_pred, "global")

    def process_final_config(
        self, final: int | dict[str, Any] | None, prefix: str
    ) -> None:
        """Process a final layer configuration.

        Parameters
        ----------
        final : Union[int, dict]
            Final layer configuration
        prefix : str
            Name of the final layer
        """
        # If the final layer is not specified, nothing to do here
        if final is None:
            setattr(self, f"{prefix}_pred_keys", [])
            return

        # If the final layer is specified as a number, use linear layer
        if isinstance(final, int):
            final = {"provider": "linear", "out_channels": final}

        # Process the configuration dictionary otherwise
        out_keys = []
        in_channels = getattr(self.gnn, f"{prefix}_feature_size")
        if "provider" in final or "name" in final:
            # Initialize a single final layer (single prediction of this type)
            out_key = f"{prefix}_pred"
            out_keys.append(out_key)
            setattr(self, out_key, final_factory(in_channels, **final))

        else:
            # Otherwise, initialize one final layer per prediction type
            for key, cfg in final.items():
                # If the final layer is specified as a number, use linear layer
                out_key = f"{prefix}_{key}_pred"
                out_keys.append(out_key)
                if isinstance(cfg, int):
                    cfg = {"provider": "linear", "out_channels": cfg}
                setattr(self, out_key, final_factory(in_channels, **cfg))

        setattr(self, f"{prefix}_pred_keys", out_keys)

    def process_dbscan_config(
        self,
        shapes: Sequence[int | str] | None = None,
        min_size: int | Sequence[int] | None = None,
        **kwargs: Any,
    ) -> None:
        """Process the DBSCAN fragmenter configuration.

        Parameters
        ----------
        shapes : sequence of int or str, optional
            This should not be specified (fetched from the node configuration)
        min_size : int or sequence of int, optional
            This should not be specified (fetched from the node configuration)
        **kwargs : dict, optional
            Rest of the DBSCAN configuration
        """
        # Make sure the basic parameters are not specified twice
        if shapes is not None or min_size is not None:
            raise ValueError(
                "Do not specify 'shapes' or 'min_size' in the "
                "`dbscan` block, it is shared with the `node` block"
            )

        # Initialize DBSCAN fragmenter
        self.dbscan = DBSCAN(
            shapes=self.node_type, min_size=self.node_min_size, **kwargs
        )

    def materialize_graph(
        self,
        data: ClusterLabelBatch | TensorBatch | None = None,
        coord_label: TensorBatch | None = None,
        clusts: IndexBatch | None = None,
        edge_index: EdgeIndexBatch | None = None,
        node_features: TensorBatch | None = None,
        edge_features: TensorBatch | None = None,
        global_features: TensorBatch | None = None,
        shapes: TensorBatch | None = None,
        groups: TensorBatch | None = None,
        node_dropout_group_ids: TensorBatch | None = None,
        node_dropout_eligible: TensorBatch | None = None,
        points: TensorBatch | None = None,
        extra: TensorBatch | None = None,
    ) -> dict[str, Any]:
        """Build the deterministic graph products consumed by the GNN.

        Parameters
        ----------
        data : TensorBatch, optional
            Tensor of voxel/value pairs with shape `(N, 1 + D + N_f)`, where
            `N` is the total number of voxels, the leading column stores the
            batch ID, `D` is the image dimensionality and `N_f` is the number
            of features. When `clusts` is not provided, the features must also
            contain the labels needed to build clusters on the fly. May be
            omitted when the graph and its input features are materialized.
        coord_label : TensorBatch, optional
            (P, 1 + 2*D + 2) Tensor of label points (start/end/time/shape)
        clusts : IndexBatch, optional
            (C) List of indexes corresponding to each cluster
        edge_index : EdgeIndexBatch, optional
            (E, 2) Incidence matrix. If not provided, it will be built based on
            the cluster indexes and the graph configuration
        node_features : TensorBatch, optional
            (C, N_c,f) Node features. If omitted, build them with the configured
            node encoder.
        edge_features : TensorBatch, optional
            (C, N_e,f) Edge features. If not provided, they will be built based on
            the cluster indexes and the edge encoder configuration
        global_features : TensorBatch, optional
            (C, N_g,f) Global features. If not provided, they will be built based on
            the cluster indexes and the global encoder configuration
        shapes : TensorBatch, optional
            (C) List of cluster semantic class used to define the max length
        groups : TensorBatch, optional
            (C) List of node groups, one per cluster. If specified, removes
            connections between nodes that belong to different groups. Overrides
            ``graph.group_by``. Neither applies to a supplied ``edge_index``.
        node_dropout_group_ids : TensorBatch, optional
            (C) Node-aligned physical group labels used only by grouped node
            dropout. Live labels can be derived from ``data`` and ``clusts``;
            materialized training must provide them explicitly.
        node_dropout_eligible : TensorBatch, optional
            (C) Static node-aligned eligibility mask used by class-conditioned
            node dropout. Live labels can be resolved from ``select``;
            materialized training must provide the cached mask explicitly.
        points : TensorBatch, optional
            (C, 3/6) Tensor of start (and end) points
        extra : TensorBatch, optional
            (C, N_f) Batch of features to append to the existing node features

        Returns
        -------
        dict
            Static cluster membership, graph indexes, encoded features and
            augmentation metadata. No GNN, prediction head or grouping logic
            is evaluated.

        Notes
        -----
        This method defines the cache boundary for GrapPA. Training-only graph
        dropout, feature corruption and all prediction-dependent operations are
        deliberately applied later by :meth:`forward`.
        """
        result: dict[str, Any] = {}
        voxel_data = None
        if data is not None:
            voxel_data = (
                data.to_tensor_batch() if isinstance(data, ClusterLabelBatch) else data
            )

        # Construct membership only when a downstream dynamic operation needs
        # it. Supplying raw data beside a fully materialized graph is harmless.
        needs_clusts = (
            edge_index is None
            or node_features is None
            or (edge_features is None and self.edge_encoder is not None)
            or (global_features is None and self.global_encoder is not None)
            or (shapes is None and self.make_groups and self.grouping_through_track)
            or (
                self.node_dropout is not None
                and self.node_dropout.group_by is not None
                and node_dropout_group_ids is None
            )
            or (
                self.node_dropout is not None
                and self.node_dropout.select is not None
                and node_dropout_eligible is None
            )
        )
        if clusts is None and needs_clusts and data is not None:
            if not isinstance(data, ClusterLabelBatch) and self.node_source != "voxel":
                raise TypeError(
                    "Building clusters requires structured cluster labels. "
                    "Tensor input must be paired with explicit `clusts`."
                )
            clusts = self._make_clusters(data, coord_label=coord_label)
        if clusts is not None:
            result["clusts"] = clusts

        # Build the graph if it is not provided directly
        closest_index = None
        if edge_index is None:
            if data is None or clusts is None:
                raise ValueError(
                    "Building edges requires both `data` and `clusts`; otherwise "
                    "provide a materialized `edge_index`."
                )
            if self.graph_constructor is None:
                raise ValueError(
                    "Must provide edge_index or graph configuration to build it."
                )
            shapes = self._get_shapes(data, clusts, shapes)
            edge_index, closest_index = self._make_edge_index(
                data, clusts, shapes=shapes, groups=groups
            )
        elif shapes is not None or (self.make_groups and self.grouping_through_track):
            # Explicit shapes may be cached as floating-point tensors; restore
            # their categorical representation before grouping uses them.
            shapes = self._get_shapes(data, clusts, shapes)

        # Enforce the model-level safety ceiling at the first common boundary
        # shared by live and cached graphs. Applying it before edge encoding
        # avoids allocating feature rows for pathological entries.
        edge_selection = self._edge_count_selection(edge_index)
        if edge_selection is not None:
            edge_index = edge_selection.filter_edge_index(edge_index)
            if edge_features is not None:
                edge_features = edge_selection.filter_tensor(edge_features)

        # Fetch the node features
        if node_features is None:
            if data is None or clusts is None:
                raise ValueError(
                    "Running the node encoder requires both `data` and `clusts`; "
                    "otherwise provide materialized `node_features`."
                )
            if self.node_encoder is None:
                raise ValueError(
                    "Must provide node_features or node encoder configuration to build them."
                )
            encoded_nodes = self.node_encoder(
                data, clusts, coord_label=coord_label, points=points, extra=extra
            )

            if isinstance(encoded_nodes, tuple):
                # If the output of the node encoder is a tuple, separate points
                if len(encoded_nodes) != 2:
                    raise TypeError(
                        "Node encoders must return TensorBatch or a pair of "
                        "TensorBatch objects."
                    )
                node_features, encoded_points = cast(
                    tuple[TensorBatch, TensorBatch], encoded_nodes
                )
                point_tensor = encoded_points.torch_tensor()
                if point_tensor.shape[1] != 6:
                    raise ValueError(
                        "Endpoint-producing node encoders must return six "
                        "coordinates per cluster."
                    )
                start_points, end_points = point_tensor.split(3, dim=1)

                result["start_points"] = TensorBatch(
                    start_points,
                    encoded_points.counts,
                    coord_cols=np.array([0, 1, 2]),
                )
                result["end_points"] = TensorBatch(
                    end_points,
                    encoded_points.counts,
                    coord_cols=np.array([0, 1, 2]),
                )
                points = encoded_points
            else:
                node_features = cast(TensorBatch, encoded_nodes)

        # Fetch the edge features
        if edge_features is None and self.edge_encoder is not None:
            if voxel_data is None or clusts is None:
                raise ValueError(
                    "Running the edge encoder requires both `data` and `clusts`; "
                    "otherwise provide materialized `edge_features`."
                )
            edge_features = cast(
                TensorBatch,
                self.edge_encoder(
                    voxel_data, clusts, edge_index, closest_index=closest_index
                ),
            )

        # Fetch the global_features
        if global_features is None and self.global_encoder is not None:
            if voxel_data is None or clusts is None:
                raise ValueError(
                    "Running the global encoder requires both `data` and `clusts`; "
                    "otherwise provide materialized `global_features`."
                )
            global_features = cast(TensorBatch, self.global_encoder(voxel_data, clusts))

        # Resolve static augmentation metadata while structured truth and
        # membership are available. Cached training reuses these products.
        if (
            node_dropout_group_ids is None
            and self.node_dropout is not None
            and self.node_dropout.group_by is not None
            and isinstance(data, ClusterLabelBatch)
            and clusts is not None
        ):
            node_dropout_group_ids = get_cluster_label_batch(
                data, clusts, self.node_dropout.group_by
            )
        if (
            node_dropout_eligible is None
            and self.node_dropout is not None
            and self.node_dropout.select is not None
            and isinstance(data, ClusterLabelBatch)
            and clusts is not None
        ):
            node_dropout_eligible = self.node_dropout.build_eligibility(data, clusts)

        result["edge_index"] = edge_index
        result["node_features"] = node_features
        if edge_selection is not None:
            result["edge_keep"] = edge_selection.keep
        if edge_features is not None:
            result["edge_features"] = edge_features
        if global_features is not None:
            result["global_features"] = global_features
        if shapes is not None:
            result["shapes"] = shapes
        if node_dropout_group_ids is not None:
            result["node_dropout_group_ids"] = node_dropout_group_ids
        if node_dropout_eligible is not None:
            result["node_dropout_eligible"] = node_dropout_eligible

        # Materialized products retain all graph partition metadata needed by
        # the GNN. Validate event boundaries before touching their payloads.
        self._validate_materialized_inputs(
            node_features,
            edge_features,
            global_features,
            edge_index,
            shapes,
        )

        return result

    def _edge_count_selection(self, edge_index: EdgeIndexBatch) -> EdgeSelection | None:
        """Build a selection which removes every edge from oversized entries.

        Parameters
        ----------
        edge_index : EdgeIndexBatch
            Materialized graph before applying the model-level edge ceiling.

        Returns
        -------
        EdgeSelection or None
            Original-axis selection for an oversized batch, or ``None`` when
            no ceiling is configured or all entries satisfy it.
        """
        if self.max_edge_count is None:
            return None

        counts = self._counts_numpy(edge_index.counts)
        oversized = counts > self.max_edge_count
        if not np.any(oversized):
            return None

        # Repeat the per-entry decision over the flat edge axis. This removes
        # whole pathological graphs and preserves all node-aligned objectives.
        keep = np.repeat(~oversized, counts)
        selection = EdgeSelection(TensorBatch(keep, counts))
        warn(
            f"Found {np.count_nonzero(oversized)} graph entry(ies) above "
            f"max_edge_count={self.max_edge_count}; all edges for those "
            "entries were removed.",
            RuntimeWarning,
            stacklevel=2,
        )
        return selection

    def _augment_materialized_graph(self, graph: dict[str, Any]) -> dict[str, Any]:
        """Apply training-only augmentation to one materialized graph.

        Parameters
        ----------
        graph : dict
            Output of :meth:`materialize_graph`.

        Returns
        -------
        dict
            Graph products filtered and corrupted consistently for the current
            training iteration.
        """
        result = dict(graph)
        edge_index = cast(EdgeIndexBatch, result["edge_index"])
        node_features = cast(TensorBatch, result["node_features"])
        edge_features = cast(TensorBatch | None, result.get("edge_features"))

        # A deterministic edge ceiling may already define an original-axis
        # selection. Compose subsequent training draws onto that same axis so
        # cached supervision is filtered exactly once.
        edge_selection = (
            EdgeSelection(cast(TensorBatch, result["edge_keep"]))
            if "edge_keep" in result
            else None
        )
        if self.edge_dropout is not None:
            dropout_selection = self.edge_dropout(edge_index)
            edge_index = dropout_selection.filter_edge_index(edge_index)
            if edge_features is not None:
                edge_features = dropout_selection.filter_tensor(edge_features)
            edge_selection = (
                dropout_selection
                if edge_selection is None
                else edge_selection.compose(dropout_selection)
            )

        # Every node-aligned product and every incident edge follows one draw.
        if self.node_dropout is not None:
            node_selection = self.node_dropout(
                node_features.counts,
                result.get("node_dropout_group_ids"),
                result.get("node_dropout_eligible"),
            )
            edge_index, incident_selection = node_selection.filter_edge_index(
                edge_index
            )
            node_features = node_selection.filter_tensor(node_features)
            if edge_features is not None:
                edge_features = incident_selection.filter_tensor(edge_features)
            for key in (
                "shapes",
                "node_dropout_group_ids",
                "node_dropout_eligible",
                "start_points",
                "end_points",
            ):
                if key in result:
                    result[key] = node_selection.filter_tensor(result[key])
            if "clusts" in result:
                result["clusts"] = node_selection.filter_index(result["clusts"])
            edge_selection = (
                incident_selection
                if edge_selection is None
                else edge_selection.compose(incident_selection)
            )
            result["node_keep"] = node_selection.keep

        # Noise precedes masking so perturbations cannot refill masked values.
        if self.node_feature_noise is not None:
            node_features = self.node_feature_noise(node_features)
        if self.node_feature_mask is not None:
            node_features = self.node_feature_mask(node_features)
        if self.edge_feature_noise is not None:
            if edge_features is None:
                raise ValueError(
                    "Edge feature noise requires materialized or encoded "
                    "`edge_features`."
                )
            edge_features = self.edge_feature_noise(edge_features)
        if self.edge_feature_mask is not None:
            if edge_features is None:
                raise ValueError(
                    "Edge feature masking requires materialized or encoded "
                    "`edge_features`."
                )
            edge_features = self.edge_feature_mask(edge_features)

        result["edge_index"] = edge_index
        result["node_features"] = node_features
        if edge_features is not None:
            result["edge_features"] = edge_features
        if edge_selection is not None:
            result["edge_keep"] = edge_selection.keep
        return result

    def forward(
        self,
        data: ClusterLabelBatch | TensorBatch | None = None,
        coord_label: TensorBatch | None = None,
        clusts: IndexBatch | None = None,
        edge_index: EdgeIndexBatch | None = None,
        node_features: TensorBatch | None = None,
        edge_features: TensorBatch | None = None,
        global_features: TensorBatch | None = None,
        shapes: TensorBatch | None = None,
        groups: TensorBatch | None = None,
        node_dropout_group_ids: TensorBatch | None = None,
        node_dropout_eligible: TensorBatch | None = None,
        points: TensorBatch | None = None,
        extra: TensorBatch | None = None,
    ) -> dict[str, Any]:
        """Materialize a graph, evaluate the GNN and build predictions.

        Parameters are identical to :meth:`materialize_graph`. Fully cached
        graph products may be supplied without raw voxel data or membership.

        Returns
        -------
        dict
            Native graph diagnostics, configured predictions and optional
            grouping assignments.
        """
        graph = self.materialize_graph(
            data=data,
            coord_label=coord_label,
            clusts=clusts,
            edge_index=edge_index,
            node_features=node_features,
            edge_features=edge_features,
            global_features=global_features,
            shapes=shapes,
            groups=groups,
            node_dropout_group_ids=node_dropout_group_ids,
            node_dropout_eligible=node_dropout_eligible,
            points=points,
            extra=extra,
        )
        if self.training:
            graph = self._augment_materialized_graph(graph)

        edge_index = cast(EdgeIndexBatch, graph["edge_index"])
        node_features = cast(TensorBatch, graph["node_features"])
        edge_features = cast(TensorBatch | None, graph.get("edge_features"))
        global_features = cast(TensorBatch | None, graph.get("global_features"))
        shapes = cast(TensorBatch | None, graph.get("shapes"))

        # Only stable public diagnostics escape the internal graph dictionary.
        result = {
            key: value
            for key, value in graph.items()
            if key
            in {
                "clusts",
                "edge_index",
                "start_points",
                "end_points",
                "node_keep",
                "edge_keep",
            }
        }
        if self.return_features:
            for key in (
                "node_features",
                "edge_features",
                "global_features",
                "node_dropout_group_ids",
                "node_dropout_eligible",
            ):
                if key in graph:
                    result[key] = graph[key]

        self._validate_materialized_inputs(
            node_features,
            edge_features,
            global_features,
            edge_index,
            shapes,
        )

        # Bring graph indexes to the node-feature device. Graph construction
        # remains CPU-based, while message passing operates on Torch tensors.
        node_tensor = node_features.torch_tensor()
        index = torch.as_tensor(
            edge_index.index,
            dtype=torch.long,
            device=node_tensor.device,
        )
        node_batch_ids = torch.as_tensor(
            node_features.batch_ids,
            dtype=torch.long,
            device=node_tensor.device,
        )

        # Pass through the model, update results
        out = self.gnn(
            node_features,
            index,
            edge_features,
            global_features,
            node_batch_ids,
        )

        # Loop over the necessary node/edge/global predictions, store output
        for output_type in self.out_types:
            prediction_keys = getattr(self, f"{output_type}_pred_keys")
            feature_key = f"{output_type}_features"
            if prediction_keys and feature_key not in out:
                raise RuntimeError(
                    f"The GNN did not produce `{feature_key}` for its configured "
                    "prediction head."
                )
            for key in prediction_keys:
                result[key] = cast(TensorBatch, getattr(self, key)(out[feature_key]))

        # If requested, build node groups from edge predictions
        if self.make_groups:
            self._make_groups(
                result,
                edge_index,
                node_counts=node_features.counts,
                shapes=shapes,
            )

        return result

    def _make_clusters(
        self,
        data: ClusterLabelBatch | TensorBatch,
        coord_label: TensorBatch | None = None,
    ) -> IndexBatch:
        """Build node clusters from labels or configured DBSCAN fragmentation.

        Parameters
        ----------
        data : ClusterLabelBatch or TensorBatch
            Structured labels used to build clusters, or a plain tensor batch
            when each selected voxel is represented as an individual node.
        coord_label : TensorBatch, optional
            (P, 1 + 2*D + 2) Tensor of label points

        Returns
        -------
        clusts : IndexBatch
            (C, N_c, N_{c,i}) Cluster indexes

        Raises
        ------
        TypeError
            If cluster or DBSCAN fragmentation is requested with a plain
            ``TensorBatch``, which does not carry semantic or instance labels.
        """
        if self.node_source == "voxel":
            # Represent each selected voxel as a singleton graph node. With
            # structured labels, retain the usual semantic-shape selection;
            # plain tensors intentionally include every input row.
            tensor_data = (
                data.to_tensor_batch() if isinstance(data, ClusterLabelBatch) else data
            )
            selected = np.arange(len(tensor_data.data), dtype=np.int64)
            if isinstance(data, ClusterLabelBatch):
                shape_values = data.shapes.to_numpy().data
                selected = selected[np.isin(shape_values, self.node_type)]

            clusters = [np.asarray([index], dtype=np.int64) for index in selected]
            batch_ids = tensor_data.batch_ids
            if not isinstance(batch_ids, np.ndarray):
                batch_ids = batch_ids.detach().cpu().numpy()
            batch_ids = batch_ids[selected]
            counts = np.bincount(
                batch_ids.astype(np.int64),
                minlength=tensor_data.batch_size,
            )
            single_counts = np.ones(len(clusters), dtype=np.int64)
            return IndexBatch(
                clusters,
                spans=tensor_data.counts,
                counts=counts,
                single_counts=single_counts,
                default=np.empty(0, dtype=np.int64),
            )

        # All non-voxel fragmentation paths require the named semantic and
        # instance fields provided by structured cluster labels. Besides making
        # that runtime contract explicit, this narrows the type below.
        if not isinstance(data, ClusterLabelBatch):
            raise TypeError("Label clustering requires structured labels.")

        if self.dbscan is not None:
            # Use the DBSCAN fragmenter to build the clusters
            seg_label = data.shapes
            clusts, _ = self.dbscan(data.to_tensor_batch(), seg_label, coord_label)
        else:
            # Use the label tensor to build the clusters
            clusts = form_clusters_batch(
                data.to_numpy(),
                self.node_min_size,
                self.node_source,
                shapes=self.node_type,
            )

        return clusts

    def _get_shapes(
        self,
        data: ClusterLabelBatch | TensorBatch | None,
        clusts: IndexBatch | None,
        shapes: TensorBatch | None = None,
    ) -> TensorBatch | None:
        """Return per-cluster semantic labels if the graph logic needs them.

        Parameters
        ----------
        data : TensorBatch, optional
            Tensor of voxel/value pairs with shape `(N, 1 + D + N_f)`.
        clusts : IndexBatch, optional
            (C) List of indexes corresponding to each cluster
        shapes : TensorBatch, optional
            (C) Explicit semantic label per cluster

        Returns
        -------
        TensorBatch or None
            Cluster semantic labels, or `None` if they are not needed and were
            not provided.
        """
        # If shapes are provided, return them directly.
        if shapes is not None:
            # Cached TensorBatch inputs are moved to the global model dtype before
            # reaching GrapPA. Restore the categorical dtype before graph indexing.
            shapes_np = shapes.to_numpy()
            shape_values = shapes_np.numpy_tensor().astype(np.int64, copy=False)
            return TensorBatch(shape_values, shapes_np.counts)

        # If the graph constructor is not class-dependent and the grouping is not
        # track-restricted, there is no need to derive the shapes from the cluster
        # labels. Return None to indicate that the shapes are not needed.
        class_dependent_edges = self.graph_constructor is not None and isinstance(
            self.graph_constructor.max_length, np.ndarray
        )
        track_restricted_grouping = self.make_groups and self.grouping_through_track
        if not class_dependent_edges and not track_restricted_grouping:
            return None

        # If the graph constructor is class-dependent or the grouping is track-restricted,
        # derive the shapes from the cluster labels.
        if not isinstance(data, ClusterLabelBatch):
            raise TypeError(
                "Deriving semantic node labels requires structured cluster labels "
                "or an explicit `shapes` tensor."
            )
        if clusts is None:
            raise ValueError(
                "Deriving semantic node labels requires cluster membership."
            )
        data_np = data.to_numpy()
        if self.node_source == "group":
            shapes = get_cluster_primary_label_batch(data_np, clusts, "shape")
        else:
            shapes = get_cluster_label_batch(data_np, clusts, "shape")

        shape_values = shapes.numpy_tensor().astype(np.int64, copy=False)
        return TensorBatch(shape_values, shapes.counts)

    def _make_edge_index(
        self,
        data: ClusterLabelBatch | TensorBatch,
        clusts: IndexBatch,
        shapes: TensorBatch | None = None,
        groups: TensorBatch | None = None,
    ) -> tuple[EdgeIndexBatch, np.ndarray | None]:
        """Make the edge index based on the cluster indexes and the graph configuration.

        Parameters
        ----------
        data : TensorBatch
            Tensor of voxel/value pairs with shape `(N, 1 + D + N_f)`, where
            `N` is the total number of voxels, the leading column stores the
            batch ID, `D` is the image dimensionality and `N_f` is the number
            of features. The features must also contain the labels needed to
            build clusters on the fly.
        clusts : IndexBatch
            (C) List of indexes corresponding to each cluster
        shapes : TensorBatch, optional
            (C) List of cluster semantic class used to define the max length
        groups : TensorBatch, optional
            (C) List of node groups, one per cluster. If specified, removes
            connections between nodes that belong to different groups.

        Returns
        -------
        edge_index : EdgeIndexBatch
            (E, 2) Incidence matrix
        closest_index : np.ndarray
            (C, C) Closest voxel-pair index for each pair of clusters.
        """
        # Check that the graph constructor is defined
        if self.graph_constructor is None:
            raise ValueError(
                "Must provide graph configuration to build edge index from clusters."
            )

        if groups is None and self.graph_group_by is not None:
            if not isinstance(data, ClusterLabelBatch):
                raise TypeError(
                    "`graph.group_by` requires structured cluster labels or "
                    "explicit node-aligned `groups`."
                )
            groups = get_cluster_label_batch(data, clusts, self.graph_group_by)

        # Bring data to numpy for the graph construction
        data_np = data.to_numpy()
        shapes_np = None if shapes is None else shapes.to_numpy()
        groups_np = None if groups is None else groups.to_numpy()

        # Only the surviving edges need closest points. Keep the public
        # graph constructor available for callers requesting all distances.
        graph = self.graph_constructor
        if (
            isinstance(graph, CompleteGraph)
            and graph.dist_legacy
            and not graph.dist_centroid
            and graph.max_length is not None
        ):
            return graph.restricted_edges(data_np, clusts, shapes_np, groups_np)

        # Initialize the input graph
        edge_index, _, closest_index = self.graph_constructor(
            data_np, clusts, shapes_np, groups_np
        )

        return edge_index, closest_index

    def _make_groups(
        self,
        result: dict[str, Any],
        edge_index: EdgeIndexBatch,
        node_counts: Sequence[int] | np.ndarray | torch.Tensor,
        shapes: TensorBatch | None = None,
    ) -> None:
        """Make node groups based on edge predictions.

        Parameters
        ----------
        result : dict
            Model outputs containing the configured edge-prediction heads.
        edge_index : EdgeIndexBatch
            (E, 2) Incidence matrix
        node_counts : sequence[int]
            (B) Number of graph nodes in each batch entry
        shapes : TensorBatch, optional
            (C) List of cluster semantic class used to restrict track association
        """
        # Fetch the list of edge prediction keys
        edge_pred_keys = [key for key in self.edge_pred_keys if key in result]
        if not edge_pred_keys:
            raise ValueError(
                "Must provide edge predictions to build node groups. "
                "Edge predictions should be stored under keys with the format "
                "`edge{key}_pred`, where `key` is the name of the prediction head."
            )

        # Loop over the edge predictions, build node groups based on each of them
        edge_index_np = edge_index.to_numpy()
        node_counts_np = self._counts_numpy(node_counts)
        for key in edge_pred_keys:
            edge_pred = result[key].to_numpy()
            prefix = "group" + key.replace("edge", "").replace("_pred", "")
            if self.grouping_method == "threshold":
                result[f"{prefix}_pred"] = node_assignment_batch(
                    edge_index_np, edge_pred, node_counts_np
                )

            elif self.grouping_method == "score":
                if not self.grouping_through_track:
                    result[f"{prefix}_pred"] = node_assignment_score_batch(
                        edge_index_np, edge_pred, node_counts_np
                    )
                else:
                    if shapes is None:
                        raise ValueError(
                            "Must provide shapes to restrict track association."
                        )
                    shapes_np = shapes.to_numpy()
                    track_node = TensorBatch(
                        shapes_np.numpy_tensor() == TRACK_SHP,
                        counts=shapes_np.counts,
                    )
                    result[f"{prefix}_pred"] = node_assignment_score_batch(
                        edge_index_np,
                        edge_pred,
                        node_counts_np,
                        track_node,
                    )

            else:
                raise RuntimeError(
                    f"Unexpected grouping method: {self.grouping_method}."
                )

    def _validate_materialized_inputs(
        self,
        node_features: TensorBatch,
        edge_features: TensorBatch | None,
        global_features: TensorBatch | None,
        edge_index: EdgeIndexBatch,
        shapes: TensorBatch | None,
    ) -> None:
        """Validate a materialized graph before message passing.

        Cached feature rows must retain the same event partitioning as their
        graph axis. Their widths must also match the configured GNN inputs;
        otherwise an apparently valid cache would fail later inside a less
        informative tensor operation.

        Parameters
        ----------
        node_features : TensorBatch
            Node feature matrix whose counts define the graph-node partition.
        edge_features : TensorBatch, optional
            Edge feature matrix, required when the GNN consumes edge features.
        global_features : TensorBatch, optional
            Event-level feature matrix, required when the GNN consumes global
            features.
        edge_index : EdgeIndexBatch
            Materialized graph incidence matrix and node spans.
        shapes : TensorBatch, optional
            Node-aligned semantic labels used by restricted grouping.

        Raises
        ------
        ValueError
            If event partitions, feature widths or required feature families
            do not satisfy the configured GNN contract.
        """
        # Node counts and graph spans describe the same per-event node axis.
        node_counts = self._counts_numpy(node_features.counts)
        edge_spans = self._counts_numpy(edge_index.spans)
        if not np.array_equal(node_counts, edge_spans):
            raise ValueError(
                "Node feature counts must match the edge-index node spans."
            )

        # Validate payload widths before the GNN produces a matrix-shape error.
        node_width = getattr(self.gnn, "node_feats", None)
        if node_width is not None and node_features.shape[-1] != node_width:
            raise ValueError(
                f"Node features contain {node_features.shape[-1]} values per node, "
                f"but the GNN expects {node_width}."
            )

        edge_width = getattr(self.gnn, "edge_feats", None)
        if edge_features is None:
            if edge_width:
                raise ValueError(
                    f"The GNN expects {edge_width} edge features; provide "
                    "materialized `edge_features` or configure an edge encoder."
                )
        else:
            if not np.array_equal(
                self._counts_numpy(edge_features.counts),
                self._counts_numpy(edge_index.counts),
            ):
                raise ValueError(
                    "Edge feature counts must match the edge-index counts."
                )
            if edge_width is not None and edge_features.shape[-1] != edge_width:
                raise ValueError(
                    f"Edge features contain {edge_features.shape[-1]} values per "
                    f"edge, but the GNN expects {edge_width}."
                )

        global_width = getattr(self.gnn, "global_feats", None)
        if global_features is None:
            if global_width:
                raise ValueError(
                    f"The GNN expects {global_width} global features; "
                    "provide them or configure a global encoder."
                )
        elif global_features.batch_size != node_features.batch_size:
            raise ValueError(
                "Global features must have the same batch size as node features."
            )
        elif global_width is not None and global_features.shape[-1] != global_width:
            raise ValueError(
                f"Global features contain {global_features.shape[-1]} values per "
                f"entry, but the GNN expects {global_width}."
            )

        # Optional categorical products must follow the node partition too.
        if shapes is not None and not np.array_equal(
            self._counts_numpy(shapes.counts), node_counts
        ):
            raise ValueError("Node shapes must align with node features.")

    @staticmethod
    def _counts_numpy(counts: Any) -> np.ndarray:
        """Normalize compact batch-count metadata to a CPU integer array.

        Parameters
        ----------
        counts : sequence[int], np.ndarray or torch.Tensor
            Per-event item counts attached to a batched graph product.

        Returns
        -------
        np.ndarray
            One-dimensional ``int64`` counts used for backend-independent
            partition comparisons.
        """
        if isinstance(counts, np.ndarray):
            return counts.astype(np.int64, copy=False)
        if isinstance(counts, torch.Tensor):
            return counts.detach().cpu().numpy().astype(np.int64, copy=False)

        return np.asarray(counts, dtype=np.int64)


class GrapPALoss(torch.nn.Module):
    """Takes the output of the GrapPA and computes the total loss.

    For use in config:

    ..  code-block:: yaml

        model:
          name: grappa
          modules:
            grappa_loss:
              return_targets: true  # Optional: emit cacheable supervision
              node_loss:
                name: <name of the node loss>
                <dictionary of arguments to pass to the loss>
              edge_loss:
                name: <name of the edge loss>
                <dictionary of arguments to pass to the loss>
              global_loss:
                name: <name of the global loss>
                <dictionary of arguments to pass to the loss>
            loss_balancing:
              name: uncertainty

    Each specific loss block can also contain multiple losses by
    providing a name key in a loss block nested below it. Each loss name of a
    specific type should be provided with a corresponding output from GrapPA.

    With ``return_targets: true``, cacheable objectives additionally emit
    stable ``<objective>_target`` and ``<objective>_valid`` products. A later
    run can map those products through ``model.loss_input`` under the same
    parameter names and omit ``clust_label``. Any prediction-dependent target
    selection is reapplied from the current model outputs. Single objectives
    use the compact ``node_*`` or ``edge_*`` prefixes; named heads preserve
    their full prefix, for example ``node_type_target`` and
    ``node_type_valid``.

    See configuration files prefixed with `grappa_` under the `config`
    directory for detailed examples of working configurations.
    """

    def __init__(
        self,
        grappa_loss: dict[str, Any],
        grappa: dict[str, Any] | None = None,
        loss_balancing: dict[str, Any] | None = None,
    ) -> None:
        """Initialize the GrapPA loss function.

        Parameters
        ----------
        grappa_loss : dict
            Loss configuration
        grappa : dict, optional
            Model configuration supplied through the manager's shared
            model/loss contract. Individual objectives currently infer their
            required heads from the model output.
        loss_balancing : dict, optional
            Policy used to combine graph objectives. Objective classes declare
            their own likelihood families; the configuration only selects the
            policy and optional scientific priorities.
        """
        # Initialize the parent class
        super().__init__()

        self.out_types = ("node", "edge", "global")
        self.node_loss_keys: list[str] = []
        self.edge_loss_keys: list[str] = []
        self.global_loss_keys: list[str] = []
        self.return_targets = False
        self.grappa_config = grappa or {}

        # Full-chain loss blocks may carry their policy beside the native
        # GrapPA options. Standalone models normally receive it as a sibling
        # module block through the model manager.
        grappa_loss = dict(grappa_loss)
        nested_balancing = grappa_loss.pop("loss_balancing", None)
        if loss_balancing is not None and nested_balancing is not None:
            raise ValueError(
                "Specify GrapPA `loss_balancing` either beside `grappa_loss` "
                "or inside it, not both."
            )
        if loss_balancing is None:
            loss_balancing = nested_balancing

        # Process the loss configuration
        self.process_loss_config(**grappa_loss)

        # Build stable leaf names after every configured objective exists.
        families: dict[str, str] = {}
        self.loss_components: dict[str, dict[str, str] | None] = {}
        for output_type in self.out_types:
            for key in getattr(self, f"{output_type}_loss_keys"):
                prefix = key.removesuffix("_loss")
                objective = getattr(self, key)
                components = getattr(objective, "loss_families", None)
                if components is not None:
                    self.loss_components[prefix] = dict(components)
                    families.update(
                        {
                            f"{prefix}_{component}": family
                            for component, family in components.items()
                        }
                    )
                    continue
                self.loss_components[prefix] = None
                family = getattr(objective, "loss_family", None)
                if family is None:
                    raise TypeError(
                        f"GrapPA objective `{prefix}` does not declare a loss family."
                    )
                families[prefix] = family
        self.loss_balancer = LossBalancer(families, loss_balancing)

    def process_loss_config(
        self,
        node_loss: dict[str, Any] | None = None,
        edge_loss: dict[str, Any] | None = None,
        global_loss: dict[str, Any] | None = None,
        return_targets: bool = False,
    ) -> None:
        """Process the loss configuration.

        Parameters
        ----------
        node_loss : Union[dict, Dict[dict]], optional
            Node loss configuration
        edge_loss : Union[dict, Dict[dict]], optional
            Edge loss configuration
        global_loss : Union[dict, Dict[dict]], optional
            Global loss configuration
        return_targets : bool, default False
            If `True`, include the stable targets and validity masks needed to
            reproduce each cacheable node and edge objective. Objectives with
            prediction-dependent selection rebuild it on every forward pass.
        """
        # Check that there is at least one loss to apply
        if node_loss is None and edge_loss is None and global_loss is None:
            raise ValueError(
                "Must provide at least one of `node_loss`, `edge_loss` or "
                "`global_loss` to the GrapPA loss function."
            )
        self.return_targets = return_targets

        # Initialize the node/edge/global losses
        self.process_single_loss_config("node", node_loss, node_loss_factory)
        self.process_single_loss_config("edge", edge_loss, edge_loss_factory)
        self.process_single_loss_config("global", global_loss, global_loss_factory)

    def process_single_loss_config(
        self,
        prefix: str,
        loss: dict[str, Any] | None,
        constructor: Callable[[dict[str, Any]], torch.nn.Module],
    ) -> None:
        """Process a loss configuration.

        Parameters
        ----------
        prefix : str
            Name of the output type to apply the loss to
        loss : dict, optional
            Loss configuration
        constructor : callable
            Loss constructor function
        """
        # If the loss is not specified, nothing to do here
        if loss is None:
            setattr(self, f"{prefix}_loss_keys", [])
            return

        # Process the configuration dictionary otherwise
        loss_keys = []
        if "provider" in loss or "name" in loss:
            # Initialize a single loss
            loss_key = f"{prefix}_loss"
            loss_keys.append(loss_key)
            setattr(self, loss_key, constructor(loss))

        else:
            # Otherwise, initialize one loss per prediction type
            for key, cfg in loss.items():
                loss_key = f"{prefix}_{key}_loss"
                loss_keys.append(loss_key)
                setattr(self, loss_key, constructor(cfg))

        setattr(self, f"{prefix}_loss_keys", loss_keys)

    def _prediction_width(self, prefix: str) -> int:
        """Return the configured output width for one prediction head.

        Parameters
        ----------
        prefix : str
            Objective prefix such as ``node`` or ``node_type``.

        Returns
        -------
        int
            Number of values produced for each graph item.

        Raises
        ------
        ValueError
            If the GrapPA model configuration does not describe the requested
            prediction head.
        """
        output_type, _, name = prefix.partition("_")
        prediction = self.grappa_config.get("gnn_model", {}).get(f"{output_type}_pred")
        if name:
            if isinstance(prediction, dict):
                prediction = prediction.get(name)
            else:
                prediction = None
        if not isinstance(prediction, int):
            raise ValueError(
                f"Cannot materialize `{prefix}` targets without its configured "
                "prediction-head width."
            )
        return prediction

    def materialize_targets(
        self,
        clust_label: ClusterLabelBatch,
        coord_label: TensorBatch | None = None,
        graph_label: EdgeIndexBatch | None = None,
        **graph: Any,
    ) -> dict[str, TensorBatch]:
        """Build all configured static targets and validity masks.

        Parameters
        ----------
        clust_label : ClusterLabelBatch
            Structured voxel truth used by GrapPA objectives.
        coord_label : TensorBatch, optional
            Particle start and end coordinates used by geometric objectives.
        graph_label : EdgeIndexBatch, optional
            Reference truth graph used by particle-forest supervision.
        **graph : object
            Materialized graph products, including cluster membership, graph
            indexes and any encoded endpoints needed by an objective.

        Returns
        -------
        dict
            Stable ``<objective>_target`` and ``<objective>_valid`` products.

        Raises
        ------
        ValueError
            If a configured objective has prediction-dependent targets which
            cannot be represented by the static cache contract.
        """
        result: dict[str, TensorBatch] = {}
        overlap_cache: ClusterOverlapCache = {}
        for output_type in self.out_types:
            for key in getattr(self, f"{output_type}_loss_keys"):
                prefix = key.removesuffix("_loss")
                objective = getattr(self, key)
                if output_type == "global" or not getattr(
                    objective, "cacheable_targets", True
                ):
                    raise ValueError(
                        f"Objective `{prefix}` does not support static target "
                        "materialization."
                    )
                builder = getattr(objective, "materialize_target", None)
                if builder is None:
                    raise ValueError(
                        f"Objective `{prefix}` does not implement static target "
                        "materialization."
                    )

                extra: dict[str, Any] = {}
                if getattr(objective, "materialize_uses_prediction_width", False):
                    extra["num_classes"] = self._prediction_width(prefix)
                target = builder(
                    clust_label=clust_label,
                    coord_label=coord_label,
                    true_edge_index=graph_label,
                    overlap_cache=overlap_cache,
                    **graph,
                    **extra,
                )
                result[f"{prefix}_target"] = target["target"]
                result[f"{prefix}_valid"] = target["valid"]
        return result

    def forward(
        self,
        clust_label: ClusterLabelBatch | None = None,
        coord_label: TensorBatch | None = None,
        graph_label: EdgeIndexBatch | None = None,
        iteration: int | None = None,
        **output: Any,
    ) -> dict[str, Any]:
        """Apply the node/edge/global losses to the logits from GrapPA.

        Parameters
        ----------
        clust_label : ClusterLabelBatch
            (N, 1 + D + N_f) Tensor of voxel/value pairs
            - N is the the total number of voxels in the image
            - 1 is the batch ID
            - D is the number of dimensions in the input image
            - N_f is is the number of cluster labels
        coord_label : TensorBatch, optional
            (P, 1 + D + 8) Tensor of start/end point labels for each
            true particle in the image
        graph_label : EdgeIndexBatch, optional
            (2, E) Tensor of edges that correspond to physical
            connections between true particle in the image
        iteration : int, optional
            Iteration index
        **output : dict
            Output of the GrapPA model
        """
        # Loop and apply the losses
        result: dict[str, Any] = {}

        # Objectives often match the same clusters to the same truth field.
        # Cache those geometrical overlaps for the duration of this forward.
        overlap_cache: ClusterOverlapCache = {}
        num_losses = 0
        total_loss: torch.Tensor | None = None
        total_accuracy = 0.0
        pending_terms: dict[str, tuple[torch.Tensor, str, bool, float]] = {}
        for t in self.out_types:
            loss_keys = getattr(self, f"{t}_loss_keys")
            for key in loss_keys:
                # Route each configured loss to the prediction head with the
                # matching name. Single heads naturally map, e.g.
                # ``edge_loss`` -> ``edge_pred``.
                prediction_key = key.removesuffix("_loss") + "_pred"
                if prediction_key not in output:
                    raise KeyError(
                        f"Loss `{key}` requires model output `{prediction_key}`."
                    )
                extra = {}
                prefix = key.removesuffix("_loss")
                generic_prediction_key = f"{t}_pred"
                if prediction_key != generic_prediction_key:
                    extra[generic_prediction_key] = output[prediction_key]

                # Cached supervision follows the same objective prefix as the
                # prediction. Both products are required as one atomic pair.
                target_key = f"{prefix}_target"
                valid_key = f"{prefix}_valid"
                has_target = target_key in output
                has_valid = valid_key in output
                if has_target != has_valid:
                    raise ValueError(
                        f"Cached objective `{prefix}` requires both `{target_key}` "
                        f"and `{valid_key}`."
                    )

                objective = getattr(self, key)
                cacheable = getattr(objective, "cacheable_targets", True)
                if (has_target or self.return_targets) and not cacheable:
                    raise ValueError(
                        f"Objective `{prefix}` does not support the single target "
                        "and validity-mask cache contract."
                    )
                if has_target:
                    labels = output[target_key]
                    valid_mask = output[valid_key]
                    if t == "node" and "node_keep" in output:
                        node_selection = NodeSelection(output["node_keep"])
                        labels = node_selection.filter_tensor(labels)
                        valid_mask = node_selection.filter_tensor(valid_mask)
                    extra["labels"] = labels
                    extra["valid_mask"] = valid_mask
                extra["return_target"] = self.return_targets

                # Compute the loss
                out = objective(
                    clust_label=clust_label,
                    coord_label=coord_label,
                    true_edge_index=graph_label,
                    iteration=iteration,
                    overlap_cache=overlap_cache,
                    **output,
                    **extra,
                )
                if self.return_targets and t in ("node", "edge"):
                    if "target" not in out or "valid" not in out:
                        raise RuntimeError(
                            f"Objective `{prefix}` did not return its requested "
                            "target and validity mask."
                        )

                # Increment the loss and accuracy
                loss_value = out["loss"]
                if not isinstance(loss_value, torch.Tensor):
                    raise TypeError(f"Loss `{key}` did not return a torch.Tensor.")
                total_loss = (
                    loss_value if total_loss is None else total_loss + loss_value
                )
                total_accuracy += float(out["accuracy"])
                num_losses += 1

                # Compound objectives publish named component losses; ordinary
                # objectives contribute their single native loss.
                components = self.loss_components[prefix]
                if components is None:
                    family = self.loss_balancer.families[prefix]
                    count = out.get("count")
                    pending_terms[prefix] = (
                        loss_value,
                        family,
                        count is None or int(count) > 0,
                        1.0,
                    )
                else:
                    component_scale = 1.0 / len(components)
                    for component, family in components.items():
                        component_loss = out[f"{component}_loss"]
                        component_count = out.get(f"{component}_count")
                        pending_terms[f"{prefix}_{component}"] = (
                            component_loss,
                            family,
                            component_count is None or int(component_count) > 0,
                            component_scale,
                        )

                # Update the result dictionary
                for k, v in out.items():
                    result[f"{prefix}_{k}"] = v

        # Append the total loss and total accuracy
        assert total_loss is not None
        assert num_losses > 0
        if self.loss_balancer.mode == "sum":
            combined_loss = total_loss / num_losses
            balance_metrics = {}
        else:
            # GrapPA historically averages configured objectives. Retain that
            # normalization as a producer scale for every leaf contribution.
            terms = {
                name: LossTerm(
                    value,
                    family,
                    active=active,
                    scale=component_scale / num_losses,
                )
                for name, (
                    value,
                    family,
                    active,
                    component_scale,
                ) in pending_terms.items()
            }
            combined_loss, balance_metrics = self.loss_balancer(terms)
        result["loss"] = combined_loss
        result["accuracy"] = total_accuracy / num_losses
        result.update(balance_metrics)

        return result


MODEL_SPEC = ModelSpec("grappa", GrapPA, GrapPALoss)

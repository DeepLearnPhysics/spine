"""Generic sparse point proposal decoder and particle-point PPN task."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Generic, TypeAlias, TypeVar

import torch

from spine.constants import (
    GHOST_SHP,
    TRACK_SHP,
)
from spine.data import ClusterLabelBatch, TensorBatch, TensorSchema
from spine.model import sparse
from spine.model.cnn.act_norm import act_factory, norm_factory
from spine.model.cnn.blocks import ResNetBlock
from spine.model.cnn.configuration import setup_cnn_configuration, shared_cnn_config
from spine.model.common.loss_balancing import LossTerm
from spine.model.common.weighting import get_class_weights
from spine.utils.ppn import ppn_raw_schema
from spine.utils.torch.runtime import cdist_fast

PPNOutput: TypeAlias = dict[str, TensorBatch | list[TensorBatch]]
PPNLossOutput: TypeAlias = dict[str, Any]
ProposalOutputT = TypeVar("ProposalOutputT")

__all__ = [
    "PointProposalDecoder",
    "ProposalTask",
    "PPN",
    "PPNLoss",
    "PPNOutput",
    "PPNLossOutput",
]


def _group_proposal_rows(
    coordinates: torch.Tensor, logits: torch.Tensor, foreground: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack coarse sites by event without changing the native sparse map.

    TensorBatch derives event boundaries from counts. Sparse downsampling
    can interleave events, so the three products must share a permutation.
    """
    order = torch.argsort(coordinates[:, 0], stable=True)
    return coordinates[order], logits[order], foreground[order]


@dataclass(frozen=True)
class _PPNConfig:
    """Validated PPN head configuration."""

    mask_score_threshold: float
    classify_endpoints: bool
    propagate_all: bool
    use_binary_mask: bool
    use_true_ghost_mask: bool


@dataclass(frozen=True)
class _PPNLossConfig:
    """Validated PPN loss configuration."""

    resolution: float
    point_classes: tuple[int, ...] | None
    balance_mask_loss: bool
    mask_weighting_mode: str
    balance_type_loss: bool
    type_weighting_mode: str
    reg_loss_weight: float
    type_loss_weight: float
    mask_loss_weight: float
    endpoint_loss_weight: float
    return_mask_labels: bool
    restrict_to_clusters: bool
    max_matching_pairs: int | None


@dataclass(frozen=True)
class ProposalTask:
    """Configuration of one task decoded by a point-proposal path.

    Parameters
    ----------
    name : str
        Prefix used for the task outputs.
    module_name : str
        Attribute under which the scale-wise score heads are registered.
    score_threshold : float
        Foreground probability threshold used for binary masks.
    propagate_all : bool, default False
        Propagate every decoded feature irrespective of its score.
    use_binary_mask : bool, default False
        Gate features with thresholded rather than continuous scores.
    """

    name: str
    module_name: str
    score_threshold: float
    propagate_all: bool = False
    use_binary_mask: bool = False


class PointProposalDecoder(sparse.Network, Generic[ProposalOutputT]):
    """Decode one or more sparse point-proposal tasks.

    The decoder follows the UResNet resolution schedule, fuses the matching
    skip feature at every scale and predicts a two-class foreground mask for
    each configured task. A single-task decoder reproduces the traditional
    PPN gating path. For multiple tasks, the union of their foreground
    probabilities gates the shared features, while every task retains its own
    mask heads and supervision.

    This class owns only the multiscale proposal path. Concrete tasks add
    their final regression and classification heads after :meth:`decode`.
    """

    def __init__(
        self,
        backbone: dict[str, Any],
        tasks: Sequence[ProposalTask],
        *,
        ghost: bool = False,
        use_true_ghost_mask: bool = False,
        legacy_layers: bool = True,
    ) -> None:
        """Initialize the generic proposal decoder.

        Parameters
        ----------
        backbone : dict
            Shared CNN configuration with model-specific keys removed.
        tasks : sequence of ProposalTask
            Point tasks decoded along the shared feature path.
        ghost : bool, default False
            Apply the UResNet ghost mask to proposal features.
        use_true_ghost_mask : bool, default False
            Build the ghost mask from semantic labels instead of predictions.
        legacy_layers : bool, default True
            Preserve the historical PPN normalization and bias choices. The
            standalone vertexer disables this to honor the shared CNN config.

        Raises
        ------
        ValueError
            If no task is supplied, task names collide, or the backbone is too
            shallow for a proposal path.
        """
        super().__init__(backbone.get("data_dim", 3))
        setup_cnn_configuration(self, **shared_cnn_config(backbone))
        if self.depth < 2:
            raise ValueError(
                "Point proposal decoding requires a UResNet depth of at least two."
            )
        if not tasks:
            raise ValueError("At least one point-proposal task is required.")

        task_names = [task.name for task in tasks]
        module_names = [task.module_name for task in tasks]
        if len(set(task_names)) != len(task_names):
            raise ValueError("Point-proposal task names must be unique.")
        if len(set(module_names)) != len(module_names):
            raise ValueError("Point-proposal module names must be unique.")

        self.proposal_tasks = tuple(tasks)
        self.ghost = ghost
        self.use_true_ghost_mask = use_true_ghost_mask

        # Build the scale-wise upsampling and skip-fusion path once, even when
        # multiple proposal tasks consume it.
        decoding_blocks = []
        decoding_convolutions = []
        task_heads = {task.module_name: torch.nn.ModuleList() for task in tasks}
        for level in range(self.depth - 2, -1, -1):
            normalization = (
                sparse.BatchNorm(self.num_planes[level + 1])
                if legacy_layers
                else norm_factory(self.norm_cfg, self.num_planes[level + 1])
            )
            decoding_convolutions.append(
                torch.nn.Sequential(
                    normalization,
                    act_factory(self.act_cfg),
                    sparse.ConvolutionTranspose(
                        in_channels=self.num_planes[level + 1],
                        out_channels=self.num_planes[level],
                        kernel_size=2,
                        stride=2,
                        dimension=self.dimension,
                        bias=self.allow_bias if not legacy_layers else False,
                    ),
                )
            )

            blocks = []
            for repetition in range(self.reps):
                block_options: dict[str, Any] = {}
                if not legacy_layers:
                    block_options.update(
                        normalization=self.norm_cfg,
                        bias=self.allow_bias,
                    )
                blocks.append(
                    ResNetBlock(
                        self.num_planes[level] * (2 if repetition == 0 else 1),
                        self.num_planes[level],
                        dimension=self.dimension,
                        activation=self.act_cfg,
                        **block_options,
                    )
                )
            decoding_blocks.append(torch.nn.Sequential(*blocks))
            for heads in task_heads.values():
                heads.append(sparse.Linear(self.num_planes[level], 2))

        self.decoding_conv = torch.nn.Sequential(*decoding_convolutions)
        self.decoding_block = torch.nn.Sequential(*decoding_blocks)
        for module_name, heads in task_heads.items():
            setattr(self, module_name, heads)
        self.expand_as = ExpandAs()

        # Ghost utilities are registered here so the legacy PPN state-dict
        # hierarchy remains unchanged.
        self.masker = AttentionMask() if ghost else None
        self.merge_concat = MergeConcat() if ghost else None
        self.ghost_mask = GhostMask(self.dimension) if ghost else None

    def _decoder_features(
        self,
        decoder_tensors: Sequence[sparse.SparseTensor],
        ghost: sparse.SparseTensor | None,
        seg_label: TensorBatch | None,
    ) -> tuple[list[sparse.SparseTensor], list[sparse.SparseTensor]]:
        """Return decoder features and aligned ghost masks.

        Parameters
        ----------
        decoder_tensors : sequence of sparse.SparseTensor
            UResNet decoder features ordered from deep to shallow.
        ghost : sparse.SparseTensor, optional
            Predicted ghost logits at input resolution.
        seg_label : TensorBatch, optional
            Semantic labels used by truth-mask mode.

        Returns
        -------
        tuple of list of sparse.SparseTensor
            Decoder features and their scale-wise ghost masks. The second list
            is empty when ghost masking is disabled.
        """
        expected = self.depth - 1
        if len(decoder_tensors) != expected:
            raise ValueError(
                f"Expected {expected} decoder tensors, got {len(decoder_tensors)}."
            )
        if not self.ghost:
            return list(decoder_tensors), []

        assert self.ghost_mask is not None
        assert self.masker is not None
        with torch.no_grad():
            if self.use_true_ghost_mask:
                if seg_label is None:
                    raise ValueError(
                        "If `use_true_ghost_mask` is set to `True`, must "
                        "provide the `seg_label` tensor."
                    )
                labels = seg_label.values.torch_tensor()
                if labels.shape[0] != decoder_tensors[-1].reference_size:
                    raise ValueError(
                        "The label tensor length must match that of the last "
                        "UResNet layer."
                    )
                ghost_coords = decoder_tensors[-1].coordinates
                mask_features = labels < GHOST_SHP
            else:
                if ghost is None:
                    raise ValueError("Ghost masking requires ghost prediction logits.")
                ghost_coords = ghost.coordinates
                mask_features = 1.0 - torch.argmax(ghost.features, dim=1, keepdim=True)

            mask_features = mask_features.to(dtype=decoder_tensors[-1].features.dtype)
            ghost_tensor = sparse.SparseTensor(
                mask_features,
                coordinates=ghost_coords,
                coordinate_manager=decoder_tensors[-1].coordinate_manager,
                batch_size=decoder_tensors[-1].batch_size,
            )

        features, masks = [], []
        for decoder_tensor in reversed(decoder_tensors):
            mask = self.ghost_mask(ghost_tensor, decoder_tensor)
            features.append(self.masker(decoder_tensor, mask))
            masks.append(mask)
        return features[::-1], masks[::-1]

    def decode(
        self,
        final_tensor: sparse.SparseTensor,
        decoder_tensors: Sequence[sparse.SparseTensor],
        ghost: sparse.SparseTensor | None = None,
        seg_label: TensorBatch | None = None,
    ) -> tuple[sparse.SparseTensor, dict[str, dict[str, list[TensorBatch]]]]:
        """Decode the UResNet pyramid and collect task-specific masks.

        Returns
        -------
        sparse.SparseTensor
            Final shared proposal features at input resolution.
        dict
            Per-task ``layers``, binary ``masks`` and ``coords`` products.
        """
        features, ghost_masks = self._decoder_features(
            decoder_tensors, ghost, seg_label
        )
        outputs = {
            task.name: {"layers": [], "masks": [], "coords": []}
            for task in self.proposal_tasks
        }

        x = final_tensor
        for level, upsample in enumerate(self.decoding_conv):
            x = upsample(x)
            if self.ghost:
                assert self.masker is not None
                assert self.merge_concat is not None
                x = self.masker(x, ghost_masks[level])
                x = self.merge_concat(features[level], x)
            else:
                x = sparse.cat(features[level], x)
            x = self.decoding_block[level](x)

            probability_tensors = []
            for task in self.proposal_tasks:
                heads = getattr(self, task.module_name)
                scores = heads[level](x)
                scores_prob = sparse.softmax(scores, dim=1)
                probability_tensors.append(scores_prob)
                foreground = scores_prob.features[:, 1:] > task.score_threshold

                # The final plane retains input order for point regression.
                # Keep the sparse probabilities in native order for gating.
                coordinates, logits = scores.coordinates, scores.features
                if level < len(self.decoding_conv) - 1:
                    coordinates, logits, foreground = _group_proposal_rows(
                        coordinates, logits, foreground
                    )
                counts = scores.counts
                outputs[task.name]["coords"].append(
                    TensorBatch(
                        coordinates,
                        counts,
                        has_batch_col=True,
                        coord_cols=tuple(range(1, self.dimension + 1)),
                    )
                )
                outputs[task.name]["layers"].append(
                    TensorBatch(
                        logits,
                        counts,
                        schema=TensorSchema(
                            feature_fields={"mask_logits": (0, 1)},
                            feats_only=True,
                        ),
                    )
                )
                outputs[task.name]["masks"].append(
                    TensorBatch(
                        foreground,
                        counts,
                        schema=TensorSchema(
                            feature_fields={"foreground": (0,)},
                            feats_only=True,
                        ),
                    )
                )

            # A shared decoder propagates the union of task foreground scores.
            # Each task's own logits remain independent and deeply supervised.
            if len(self.proposal_tasks) == 1:
                task = self.proposal_tasks[0]
                expanded = self.expand_as(
                    probability_tensors[0],
                    x.features.shape,
                    propagate_all=task.propagate_all,
                    use_binary_mask=task.use_binary_mask,
                    score_threshold=task.score_threshold,
                )
                x = x * expanded.detach()
                continue

            probabilities = [tensor.features[:, 1:] for tensor in probability_tensors]
            gate = torch.stack(probabilities, dim=0).amax(dim=0)
            if any(task.propagate_all for task in self.proposal_tasks):
                gate = torch.ones_like(gate)
            elif any(task.use_binary_mask for task in self.proposal_tasks):
                thresholds = torch.as_tensor(
                    [task.score_threshold for task in self.proposal_tasks],
                    dtype=gate.dtype,
                    device=gate.device,
                )[:, None, None]
                gate = (torch.stack(probabilities, dim=0) > thresholds).any(dim=0)
            x = x * gate.expand_as(x.features).detach()

        if not torch.equal(  # pragma: no cover - sparse backend invariant
            x.coordinates, features[-1].coordinates
        ):
            raise ValueError(
                "Final proposal coordinates must match the highest-resolution "
                "UResNet decoder plane."
            )
        return x, outputs

    @abstractmethod
    def forward(
        self,
        final_tensor: sparse.SparseTensor,
        decoder_tensors: Sequence[sparse.SparseTensor],
        ghost: sparse.SparseTensor | None = None,
        seg_label: TensorBatch | None = None,
    ) -> ProposalOutputT:
        """Run the generic decoder without a task-specific final head.

        Parameters
        ----------
        final_tensor : sparse.SparseTensor
            Deepest UResNet encoder representation.
        decoder_tensors : sequence of sparse.SparseTensor
            UResNet decoder planes ordered from deep to shallow.
        ghost : sparse.SparseTensor, optional
            Predicted ghost logits at input resolution.
        seg_label : TensorBatch, optional
            Semantic truth used when true ghost masking is configured.

        Returns
        -------
        sparse.SparseTensor
            Final shared proposal feature plane.
        dict
            Multiscale mask products keyed by proposal task.

        Notes
        -----
        Concrete point tasks normally override this method to format their
        final predictions.
        """
        raise NotImplementedError


class PPN(PointProposalDecoder[PPNOutput]):
    """Predict sparse points of interest from UResNet feature planes.

    PPN follows the UResNet decoder resolution schedule. At each level it
    predicts foreground logits and uses their probabilities to gate features
    propagated to the next level. The final plane predicts a sub-voxel offset,
    semantic point type, foreground logits, and optionally track endpoint
    class. When ghost masking is enabled, decoder features are pruned before
    they enter the proposal path.

    Notes
    -----
    The returned ``ppn_points`` is restored to the original input row order;
    ``ppn_points_unique`` contains one prediction per active sparse site.

    See Also
    --------
    PPNLoss
        Supervised objective for PPN outputs.
    spine.model.uresnet.ppn.UResNetPPN
        Task model that combines the UResNet segmentation backbone and PPN.
    """

    def __init__(
        self,
        uresnet: dict[str, Any],
        ppn: dict[str, Any],
        vertex: dict[str, Any] | None = None,
    ) -> None:
        """Initialize the point proposal decoder.

        Parameters
        ----------
        uresnet : dict
            UResNet configuration. PPN consumes ``num_classes``, ``ghost`` and
            the shared CNN parameters.
        ppn : dict
            Proposal-head configuration.
        vertex : dict, optional
            Vertex-head configuration. When provided, the particle-point and
            vertex tasks share this proposal decoder but retain distinct mask
            and final prediction heads.
        """
        # Initialize the shared backbone configuration. Ghost handling belongs
        # to the UResNet configuration so the PPN block cannot override it.
        backbone = dict(uresnet)
        try:
            self.num_classes = int(backbone.pop("num_classes"))
        except KeyError as err:
            raise ValueError(
                "The UResNet configuration must define `num_classes`."
            ) from err
        self.ghost = bool(backbone.pop("ghost", False))

        # Store the PPN-specific configuration.
        config = self._parse_model_config(**ppn)
        self.mask_score_threshold = config.mask_score_threshold
        self.classify_endpoints = config.classify_endpoints
        self.propagate_all = config.propagate_all
        self.use_binary_mask = config.use_binary_mask
        self.use_true_ghost_mask = config.use_true_ghost_mask
        if self.use_true_ghost_mask and not self.ghost:
            raise ValueError("`use_true_ghost_mask` requires UResNet `ghost: true`.")

        tasks = [
            ProposalTask(
                "ppn",
                "ppn_masks",
                self.mask_score_threshold,
                self.propagate_all,
                self.use_binary_mask,
            )
        ]
        self.vertex_score_threshold = 0.5
        if vertex is not None:
            vertex_config = dict(vertex)
            self.vertex_score_threshold = float(
                vertex_config.pop(
                    "mask_score_threshold",
                    vertex_config.pop("score_threshold", 0.5),
                )
            )
            if vertex_config:
                unexpected = ", ".join(sorted(vertex_config))
                raise TypeError(f"Unexpected vertex configuration: {unexpected}.")
            if not 0.0 <= self.vertex_score_threshold <= 1.0:
                raise ValueError(
                    "Vertex `mask_score_threshold` must be between zero and one."
                )
            tasks.append(
                ProposalTask(
                    "vertex",
                    "vertex_pred",
                    self.vertex_score_threshold,
                )
            )

        # Register the generic multiscale decoder under the historical PPN
        # attribute names to preserve legacy checkpoint compatibility.
        super().__init__(
            backbone,
            tasks,
            ghost=self.ghost,
            use_true_ghost_mask=self.use_true_ghost_mask,
        )

        # Initialize the task-specific heads at input resolution.
        num_output = self.num_planes[0]
        self.final_block = ResNetBlock(
            num_output,
            num_output,
            dimension=self.dimension,
            activation=self.act_cfg,
        )
        self.ppn_pixel_pos = sparse.Linear(num_output, self.dimension)
        self.ppn_type = sparse.Linear(num_output, self.num_classes)
        self.ppn_endpoint = (
            sparse.Linear(num_output, 2) if self.classify_endpoints else None
        )

        self.vertex_regression = None
        if vertex is not None:
            self.vertex_regression = sparse.Convolution(
                num_output,
                self.dimension,
                kernel_size=3,
                stride=1,
                dimension=self.dimension,
                bias=self.allow_bias,
            )

    @staticmethod
    def _parse_model_config(
        mask_score_threshold: float = 0.5,
        classify_endpoints: bool = False,
        propagate_all: bool = False,
        use_binary_mask: bool = False,
        use_true_ghost_mask: bool = False,
    ) -> _PPNConfig:
        """Validate and normalize the PPN-specific configuration.

        Parameters
        ----------
        mask_score_threshold : float, default 0.5
            Foreground probability above which a site is marked positive.
        classify_endpoints : bool, default False
            Predict start-versus-end logits for track points.
        propagate_all : bool, default False
            Replace foreground probabilities with ones so every feature is
            propagated.
        use_binary_mask : bool, default False
            Threshold foreground probabilities before feature gating.
        use_true_ghost_mask : bool, default False
            Use segmentation labels rather than predicted ghost logits.

        Returns
        -------
        _PPNConfig
            Normalized PPN configuration.

        Raises
        ------
        ValueError
            If ``mask_score_threshold`` is outside ``[0, 1]``.
        """
        if not 0.0 <= mask_score_threshold <= 1.0:
            raise ValueError("`mask_score_threshold` must be between zero and one.")
        return _PPNConfig(
            mask_score_threshold=mask_score_threshold,
            classify_endpoints=classify_endpoints,
            propagate_all=propagate_all,
            use_binary_mask=use_binary_mask,
            use_true_ghost_mask=use_true_ghost_mask,
        )

    def forward(
        self,
        final_tensor: sparse.SparseTensor,
        decoder_tensors: Sequence[sparse.SparseTensor],
        ghost: sparse.SparseTensor | None = None,
        seg_label: TensorBatch | None = None,
    ) -> PPNOutput:
        """Predict points of interest from UResNet feature tensors.

        Parameters
        ----------
        final_tensor : sparse.SparseTensor
            Deepest UResNet encoder representation.
        decoder_tensors : sequence of sparse.SparseTensor
            UResNet decoder feature planes ordered from deep to shallow.
        ghost : sparse.SparseTensor, optional
            Predicted ghost logits on the input coordinate map.
        seg_label : TensorBatch, optional
            Segmentation labels used when ``use_true_ghost_mask`` is enabled.

        Returns
        -------
        PPNOutput
            Point predictions, foreground masks, logits and coordinates at
            each proposal resolution.

        Raises
        ------
        ValueError
            If required ghost inputs are missing, labels do not align with the
            input reference, or proposal outputs do not align by event.
        """
        x, proposal_outputs = self.decode(
            final_tensor,
            decoder_tensors,
            ghost,
            seg_label,
        )
        ppn_outputs = proposal_outputs["ppn"]
        ppn_masks = ppn_outputs["masks"]
        ppn_layers = ppn_outputs["layers"]
        ppn_coords = ppn_outputs["coords"]

        # Apply the task-specific heads after the shared decoder is complete.
        final_counts = x.counts
        ppn_output_coords = TensorBatch(
            x.canonical_coordinates,
            final_counts,
            has_batch_col=True,
            coord_cols=tuple(range(1, self.dimension + 1)),
        )

        x = self.final_block(x)
        pixel_pos = self.ppn_pixel_pos(x)
        ppn_type = self.ppn_type(x)
        ppn_endpoint = None
        if self.ppn_endpoint is not None:
            ppn_endpoint = self.ppn_endpoint(x)

        # X, Y, Z, logits, and prob score
        point_features = x.replace_features(
            torch.cat(
                [
                    pixel_pos.features,
                    ppn_type.features,
                    ppn_layers[-1].torch_tensor(),
                ],
                dim=1,
            )
        )
        ppn_points_unique = point_features.to_tensor_batch(
            include_coordinates=False,
        )
        ppn_points = point_features.to_tensor_batch(
            include_coordinates=False, restore=True
        )
        raw_schema = ppn_raw_schema()
        ppn_points_unique.schema = raw_schema
        ppn_points.schema = raw_schema

        result: PPNOutput = {
            "ppn_points": ppn_points,
            "ppn_points_unique": ppn_points_unique,
            "ppn_masks": ppn_masks,
            "ppn_layers": ppn_layers,
            "ppn_coords": ppn_coords,
            "ppn_output_coords": ppn_output_coords,
        }
        if ppn_endpoint is not None:
            endpoint_schema = TensorSchema(
                feature_fields={"endpoint_logits": (0, 1)}, feats_only=True
            )
            endpoint_unique = ppn_endpoint.to_tensor_batch(
                include_coordinates=False,
            )
            endpoint = ppn_endpoint.to_tensor_batch(
                include_coordinates=False, restore=True
            )
            endpoint_unique.schema = endpoint_schema
            endpoint.schema = endpoint_schema
            result["ppn_classify_endpoints_unique"] = endpoint_unique
            result["ppn_classify_endpoints"] = endpoint

        # A jointly configured vertex task consumes the same final feature
        # plane but exposes an entirely separate output and loss contract.
        if "vertex" in proposal_outputs:
            assert self.vertex_regression is not None
            offsets = self.vertex_regression(x)
            vertex_outputs = proposal_outputs["vertex"]
            vertex_features = x.replace_features(
                torch.cat(
                    (
                        offsets.features,
                        vertex_outputs["layers"][-1].torch_tensor(),
                    ),
                    dim=1,
                )
            )
            vertex_schema = TensorSchema(
                feature_fields={
                    "offsets": tuple(range(self.dimension)),
                    "vertex_logits": (
                        self.dimension,
                        self.dimension + 1,
                    ),
                },
                feats_only=True,
            )
            vertex_points = vertex_features.to_tensor_batch(
                include_coordinates=False,
                restore=True,
            )
            vertex_points_unique = vertex_features.to_tensor_batch(
                include_coordinates=False
            )
            vertex_points.schema = vertex_schema
            vertex_points_unique.schema = vertex_schema
            result.update(
                {
                    "vertex_points": vertex_points,
                    "vertex_points_unique": vertex_points_unique,
                    "vertex_masks": vertex_outputs["masks"],
                    "vertex_layers": vertex_outputs["layers"],
                    "vertex_coords": vertex_outputs["coords"],
                    "vertex_output_coords": ppn_output_coords,
                }
            )

        return result


class PPNLoss(torch.nn.Module):
    """Compute foreground, position, type and endpoint objectives for PPN.

    Foreground cross-entropy is evaluated at every proposal resolution.
    Position and semantic type losses are evaluated at final-resolution sites
    within ``resolution`` of a target point. Endpoint classification is
    included when the model supplies endpoint logits.

    See Also
    --------
    PPN
        Network that produces the predictions consumed by this loss.
    """

    def __init__(
        self,
        uresnet: dict[str, Any],
        ppn_loss: dict[str, Any],
    ) -> None:
        """Initialize the point proposal objective.

        Parameters
        ----------
        uresnet : dict
            UResNet configuration supplying ``depth`` and ``data_dim``.
        ppn_loss : dict
            PPN loss configuration.
        """
        # Initialize the parent class
        super().__init__()

        # Store the backbone parameters required to construct proposal targets.
        try:
            self.depth = int(uresnet["depth"])
        except KeyError as err:
            raise ValueError("The UResNet configuration must define `depth`.") from err
        if self.depth < 2:
            raise ValueError("PPN loss requires a UResNet depth of at least two.")
        self.dimension = int(uresnet.get("data_dim", 3))

        # Store the normalized loss configuration.
        config = self._parse_loss_config(**ppn_loss)
        self.resolution = config.resolution
        self.point_classes = config.point_classes
        self.balance_mask_loss = config.balance_mask_loss
        self.mask_weighting_mode = config.mask_weighting_mode
        self.balance_type_loss = config.balance_type_loss
        self.type_weighting_mode = config.type_weighting_mode
        self.reg_loss_weight = config.reg_loss_weight
        self.type_loss_weight = config.type_loss_weight
        self.mask_loss_weight = config.mask_loss_weight
        self.endpoint_loss_weight = config.endpoint_loss_weight
        self.return_mask_labels = config.return_mask_labels
        self.restrict_to_clusters = config.restrict_to_clusters
        self.max_matching_pairs = config.max_matching_pairs

        # Instantiate the component loss functions.
        self.reg_loss_fn = torch.nn.MSELoss(reduction="mean")
        self.type_loss_fn = torch.nn.functional.cross_entropy
        self.end_loss_fn = torch.nn.functional.cross_entropy
        self.mask_loss = "CE"
        self.mask_loss_fn = torch.nn.functional.cross_entropy

    @staticmethod
    def _parse_loss_config(
        mask_loss: str = "CE",
        resolution: float = 5.0,
        point_classes: int | Sequence[int] | None = None,
        balance_mask_loss: bool = True,
        mask_weighting_mode: str = "const",
        balance_type_loss: bool = True,
        type_weighting_mode: str = "const",
        reg_loss_weight: float = 1.0,
        type_loss_weight: float = 1.0,
        mask_loss_weight: float = 1.0,
        endpoint_loss_weight: float = 1.0,
        return_mask_labels: bool = False,
        restrict_to_clusters: bool = False,
        max_matching_pairs: int | None = None,
    ) -> _PPNLossConfig:
        """Validate and normalize the loss function parameters.

        Parameters
        ----------
        mask_loss : str, default "CE"
            Foreground loss name. Currently only cross-entropy is supported.
        resolution : float, default 5.0
            Maximum voxel-space distance between a site and target point for
            that site to be positive.
        point_classes : int or sequence of int, optional
            Restrict supervision to target points with these semantic classes.
        balance_mask_loss : bool, default True
            Apply class weights to foreground loss.
        mask_weighting_mode : str, default "const"
            Class-weighting strategy for foreground loss.
        balance_type_loss : bool, default True
            Apply class weights to semantic type loss.
        type_weighting_mode : str, default "const"
            Class-weighting strategy for semantic type loss.
        reg_loss_weight : float, default 1.0
            Relative weight of the position regression loss.
        type_loss_weight : float, default 1.0
            Relative weight of the semantic type loss.
        mask_loss_weight : float, default 1.0
            Relative weight of the foreground loss.
        endpoint_loss_weight : float, default 1.0
            Relative weight of endpoint classification loss.
        return_mask_labels : bool, default False
            Include generated foreground targets in the result.
        restrict_to_clusters : bool, default False
            Associate sites only with target points from the same particle.
        max_matching_pairs : int, optional
            Maximum voxel-target pairs per matching block. A positive integer
            enables bounded matching only above this threshold; None disables
            chunking and preserves the original full-matrix calculation.

        Returns
        -------
        _PPNLossConfig
            Normalized PPN loss configuration.

        Raises
        ------
        ValueError
            If ``mask_loss`` is unsupported.
        """
        if max_matching_pairs is not None and (
            isinstance(max_matching_pairs, bool)
            or not isinstance(max_matching_pairs, int)
            or max_matching_pairs <= 0
        ):
            raise ValueError("`max_matching_pairs` must be a positive integer or None.")

        if point_classes is None:
            normalized_point_classes = None
        elif isinstance(point_classes, int):
            normalized_point_classes = (point_classes,)
        else:
            normalized_point_classes = tuple(point_classes)

        if mask_loss != "CE":
            raise ValueError(f"Mask loss name not recognized: {mask_loss}")
        if resolution <= 0.0:
            raise ValueError(f"`resolution` must be positive, got {resolution}.")
        loss_weights = {
            "reg_loss_weight": reg_loss_weight,
            "type_loss_weight": type_loss_weight,
            "mask_loss_weight": mask_loss_weight,
            "endpoint_loss_weight": endpoint_loss_weight,
        }
        for name, value in loss_weights.items():
            if value < 0.0:
                raise ValueError(f"`{name}` must be nonnegative, got {value}.")
        return _PPNLossConfig(
            resolution=resolution,
            point_classes=normalized_point_classes,
            balance_mask_loss=balance_mask_loss,
            mask_weighting_mode=mask_weighting_mode,
            balance_type_loss=balance_type_loss,
            type_weighting_mode=type_weighting_mode,
            reg_loss_weight=reg_loss_weight,
            type_loss_weight=type_loss_weight,
            mask_loss_weight=mask_loss_weight,
            endpoint_loss_weight=endpoint_loss_weight,
            return_mask_labels=return_mask_labels,
            restrict_to_clusters=restrict_to_clusters,
            max_matching_pairs=max_matching_pairs,
        )

    @staticmethod
    def align_coordinate_values(
        source_coords: torch.Tensor,
        source_values: torch.Tensor,
        target_coords: torch.Tensor,
        value_name: str,
        missing_value: float | int | None = None,
    ) -> torch.Tensor:
        """Align coordinate-associated values to a target sparse row order.

        The common case uses an exact coordinate-order match and returns
        immediately. The fallback coalesces duplicate source coordinates,
        checks that their values agree, and gathers them in target order.

        Parameters
        ----------
        source_coords : torch.Tensor
            ``(N, D + 1)`` source coordinates including the batch column.
        source_values : torch.Tensor
            ``(N, ...)`` values associated with the source coordinates.
        target_coords : torch.Tensor
            ``(M, D + 1)`` coordinates defining the desired row order.
        value_name : str
            Human-readable value name used in validation errors.
        missing_value : float or int, optional
            Value assigned to target coordinates absent from the source. By
            default, missing coordinates remain an error.

        Returns
        -------
        torch.Tensor
            ``(M, ...)`` values aligned to ``target_coords``.

        Raises
        ------
        ValueError
            If shapes are inconsistent, duplicate values conflict, or target
            coordinates are absent from the source.
        """
        if len(source_coords) != len(source_values):
            raise ValueError(
                f"The {value_name} coordinates and values must have matching "
                f"lengths, got {len(source_coords)} and {len(source_values)}."
            )
        if source_coords.shape[1] != target_coords.shape[1]:
            raise ValueError(
                f"The source and target coordinates for {value_name} must have "
                "the same width."
            )

        target_coords = target_coords.to(
            device=source_coords.device,
            dtype=source_coords.dtype,
        )
        if len(source_coords) == len(target_coords) and torch.equal(
            source_coords,
            target_coords,
        ):
            return source_values

        combined_coords = torch.cat((source_coords, target_coords), dim=0)
        _, inverse = torch.unique(combined_coords, dim=0, return_inverse=True)
        source_ids = inverse[: len(source_coords)]
        target_ids = inverse[len(source_coords) :]
        num_coords = int(inverse.max().item()) + 1 if len(inverse) > 0 else 0

        representatives = source_values.new_empty(
            (num_coords, *source_values.shape[1:])
        )
        if missing_value is not None:
            representatives.fill_(missing_value)
        representatives[source_ids] = source_values
        if len(source_ids) > 0 and torch.any(
            representatives[source_ids] != source_values
        ):
            raise ValueError(
                f"Duplicate coordinates carry conflicting {value_name} values."
            )

        present = torch.zeros(
            num_coords,
            dtype=torch.bool,
            device=source_coords.device,
        )
        present[source_ids] = True
        if (
            missing_value is None
            and len(target_ids) > 0
            and not bool(torch.all(present[target_ids]))
        ):
            raise ValueError(
                f"Target coordinates are missing from the {value_name} source."
            )

        return representatives[target_ids]

    @staticmethod
    def get_ppn_positives(
        coords: torch.Tensor,
        label_points: torch.Tensor,
        resolution: float,
        offset: int,
        labels: torch.Tensor | None = None,
        label_particles: torch.Tensor | None = None,
        max_matching_pairs: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Assign foreground sites to their closest valid PPN target.

        If voxel ``labels`` are provided, they restrict the mask
        applied to voxels within some distance of label points associated with
        the correct particle instance, not any particle instance.

        Parameters
        ----------
        coords : torch.Tensor
            ``(N, D)`` voxel coordinates.
        label_points : torch.Tensor
            ``(P, D)`` point coordinates.
        resolution : float
            Maximum distance at which a site is foreground.
        offset : int
            Offset that converts within-entry target indices to indices in the
            concatenated label tensor.
        labels : torch.Tensor, optional
            ``(N,)`` particle ID for each voxel.
        label_particles : torch.Tensor, optional
            ``(P,)`` particle ID associated with each label point.
        max_matching_pairs : int, optional
            Positive pair-count cap per distance block. None disables chunking.
            Blocks retain target order so nearest-target ties are unchanged.

        Returns
        -------
        tuple of torch.Tensor
            Boolean foreground mask with shape ``(N,)`` and closest global
            target index with shape ``(N,)``.

        Raises
        ------
        RuntimeError
            If pairwise distance computation does not return a matrix.
        """
        if max_matching_pairs is not None and (
            isinstance(max_matching_pairs, bool)
            or not isinstance(max_matching_pairs, int)
            or max_matching_pairs <= 0
        ):
            raise ValueError("`max_matching_pairs` must be a positive integer or None.")
        if (
            max_matching_pairs is not None
            and len(coords) * len(label_points) > max_matching_pairs
        ):
            return PPNLoss._get_chunked_ppn_positives(
                coords,
                label_points,
                resolution,
                offset,
                labels,
                label_particles,
                max_matching_pairs,
            )

        # Detach this process from the computation graph (mask not learnable)
        with torch.no_grad():
            # Compute the distance from the PPN labels to all the image points
            distance_matrix = cdist_fast(
                label_points,
                coords,
            )
            if distance_matrix is None:
                raise RuntimeError("Failed to compute the PPN distance matrix.")

            # Mask out particle voxels for which the particle ID disagrees.
            # Negative IDs represent coordinates without valid particle truth
            # and must never match an invalid point association by accident.
            if labels is not None:
                if label_particles is None:
                    raise ValueError(
                        "Point particle labels are required to restrict positives."
                    )
                invalid_particle_mask = (
                    (label_particles[:, None] < 0)
                    | (labels[None, :] < 0)
                    | (label_particles[:, None] != labels[None, :])
                )
                distance_matrix[invalid_particle_mask] = torch.inf

            # An empty target dimension has no minimum.
            if len(label_points) == 0:
                positives = torch.zeros(
                    len(coords), dtype=torch.bool, device=coords.device
                )
                return positives, torch.full_like(positives, -1, dtype=torch.long)

            # Reduce distances once, retaining the first target in a tie.
            distances, indices = distance_matrix.min(dim=0)
            positives = distances < resolution
            closest_indices = torch.where(positives, indices + offset, -1)

            return positives, closest_indices

    @staticmethod
    @torch.no_grad()
    def _get_chunked_ppn_positives(
        coords: torch.Tensor,
        label_points: torch.Tensor,
        resolution: float,
        offset: int,
        labels: torch.Tensor | None,
        label_particles: torch.Tensor | None,
        max_matching_pairs: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reduce bounded distance blocks without retaining full pair matrices."""
        if labels is not None and label_particles is None:
            raise ValueError(
                "Point particle labels are required to restrict positives."
            )
        positives = torch.zeros(len(coords), dtype=torch.bool, device=coords.device)
        closest = torch.full((len(coords),), -1, dtype=torch.long, device=coords.device)
        target_step = min(len(label_points), max_matching_pairs)
        voxel_step = max_matching_pairs // target_step
        for start in range(0, len(coords), voxel_step):
            stop = min(start + voxel_step, len(coords))
            best_distance = torch.full(
                (stop - start,),
                torch.inf,
                dtype=torch.promote_types(coords.dtype, label_points.dtype),
                device=coords.device,
            )
            best_index = torch.full_like(closest[start:stop], -1)
            for target_start in range(0, len(label_points), target_step):
                target_stop = min(target_start + target_step, len(label_points))
                distance = cdist_fast(
                    label_points[target_start:target_stop], coords[start:stop]
                )
                if distance is None:
                    raise RuntimeError("Failed to compute the PPN distance matrix.")
                if labels is not None:
                    particles = label_particles[target_start:target_stop, None]
                    voxel_labels = labels[None, start:stop]
                    invalid = (
                        (particles < 0)
                        | (voxel_labels < 0)
                        | (particles != voxel_labels)
                    )
                    distance[invalid] = torch.inf
                    del invalid
                values, indices = distance.min(dim=0)
                # Strict comparison preserves the first target in a distance tie.
                better = values < best_distance
                best_distance = torch.where(better, values, best_distance)
                best_index = torch.where(
                    better, indices + target_start + offset, best_index
                )
                del distance
            positive = best_distance < resolution
            positives[start:stop] = positive
            closest[start:stop] = torch.where(positive, best_index, -1)
        return positives, closest

    def forward(
        self,
        ppn_label: TensorBatch,
        ppn_points: TensorBatch,
        ppn_masks: Sequence[TensorBatch],
        ppn_layers: Sequence[TensorBatch],
        ppn_coords: Sequence[TensorBatch],
        ppn_output_coords: TensorBatch,
        ppn_classify_endpoints: TensorBatch | None = None,
        ppn_points_unique: TensorBatch | None = None,
        ppn_classify_endpoints_unique: TensorBatch | None = None,
        clust_label: ClusterLabelBatch | None = None,
        **_: object,
    ) -> PPNLossOutput:
        """Compute PPN losses and accuracy metrics.

        Parameters
        ----------
        ppn_label : TensorBatch
            ``(P, 1 + D + L)`` point-label table.
        ppn_points : TensorBatch
            Row-aligned final-resolution point predictions.
        ppn_masks : sequence of TensorBatch
            Predicted binary masks at each proposal resolution.
        ppn_layers : sequence of TensorBatch
            Foreground logits at each proposal resolution.
        ppn_coords : sequence of TensorBatch
            Internal sparse coordinates at each proposal resolution. These
            include a training-time lattice phase when configured.
        ppn_output_coords : TensorBatch
            Canonical coordinates at the final proposal resolution, used for
            point association and regression anchors.
        ppn_classify_endpoints : TensorBatch, optional
            Row-aligned endpoint classification logits.
        ppn_points_unique : TensorBatch, optional
            PPN predictions on unique sparse sites. When provided, these are
            used for voxel-wise losses while ``ppn_points`` remains aligned
            with the original input rows for downstream consumers.
        ppn_classify_endpoints_unique : TensorBatch, optional
            Endpoint logits on unique sparse sites.
        clust_label : ClusterLabelBatch, optional
            Raw cluster-label table used to restrict particle associations.
            Particle IDs are aligned by sparse coordinate to
            ``ppn_output_coords``; missing coordinates are treated as invalid
            rather than as positive proposal sites.
        **_ : object
            Other upstream outputs ignored by this loss.

        Returns
        -------
        PPNLossOutput
            Combined loss, component losses, accuracies, per-layer foreground
            metrics and optionally generated mask labels. The private
            ``_loss_terms`` entry carries differentiable leaf objectives and
            their likelihood metadata to the parent loss combiner.
        """
        # Initialize the basics
        num_layers = len(ppn_layers)
        expected_layers = self.depth - 1
        layer_counts = {
            "ppn_masks": len(ppn_masks),
            "ppn_layers": num_layers,
            "ppn_coords": len(ppn_coords),
        }
        invalid_counts = {
            name: count
            for name, count in layer_counts.items()
            if count != expected_layers
        }
        if invalid_counts:
            details = ", ".join(
                f"{name}={count}" for name, count in invalid_counts.items()
            )
            raise ValueError(f"Expected {expected_layers} PPN layers, got {details}.")
        batch_size = ppn_label.batch_size
        loss_points = ppn_points if ppn_points_unique is None else ppn_points_unique
        loss_endpoints = (
            ppn_classify_endpoints
            if ppn_classify_endpoints_unique is None
            else ppn_classify_endpoints_unique
        )

        # If requested, narrow down the list of label points
        if self.point_classes is not None:
            if len(self.point_classes) == 0:
                raise ValueError(
                    "Should provide at least one class to include in the loss"
                )
            labels = ppn_label.feature("shape").values.torch_tensor()
            requested = torch.as_tensor(
                self.point_classes, dtype=labels.dtype, device=labels.device
            )
            ppn_label = ppn_label.select(torch.isin(labels, requested))

        # Compute the label mask for the final PPN layer. Record which
        # label point is closest to each image voxel (defines label for it)
        coords_final = ppn_coords[-1]
        if coords_final.counts.tolist() != ppn_output_coords.counts.tolist():
            raise ValueError(
                "`ppn_output_coords` and final `ppn_coords` must have "
                "matching event counts."
            )
        if loss_points.shape[0] != coords_final.shape[0]:
            raise ValueError(
                "The PPN point predictions and final coordinates must have "
                f"matching rows, got {loss_points.shape[0]} and "
                f"{coords_final.shape[0]}."
            )
        if (
            loss_endpoints is not None
            and loss_endpoints.shape[0] != coords_final.shape[0]
        ):
            raise ValueError(
                "The endpoint predictions and final coordinates must have "
                f"matching rows, got {loss_endpoints.shape[0]} and "
                f"{coords_final.shape[0]}."
            )

        # Select coordinate columns once for the whole batch.
        label_coords = ppn_label.coords
        output_coords = ppn_output_coords.coords
        ppn_label_points = label_coords.torch_tensor()

        # Align particle IDs to the unique final-resolution sparse sites. This
        # is a no-op for the usual one-row-per-coordinate input and resolves
        # duplicate input rows when cluster-restricted supervision is enabled.
        aligned_part_labels = None
        if self.restrict_to_clusters:
            if clust_label is None:
                raise ValueError(
                    "When using 'restrict_to_clusters', must provide "
                    "'clust_label' to the PPN loss."
                )
            particle_labels = clust_label.particle_ids.torch_tensor()
            aligned_part_labels = self.align_coordinate_values(
                clust_label.data.batch_coordinates,
                particle_labels,
                ppn_output_coords.batch_coordinates,
                "particle label",
                missing_value=-1,
            )
            aligned_part_labels = TensorBatch(
                aligned_part_labels,
                coords_final.counts,
            )
            particle_ids = ppn_label.feature("particle").values

        closest_list, positive_list = [], []
        offset = 0
        for batch_index in range(batch_size):
            # If there are no label points, there are no positive points
            points_label = label_coords[batch_index]
            if len(points_label) == 0:
                positive = torch.zeros(
                    coords_final.counts[batch_index],
                    dtype=torch.bool,
                    device=coords_final.device,
                )
                closest = torch.empty_like(positive, dtype=torch.long)
                positive_list.append(positive)
                closest_list.append(closest)
                continue

            # If needed, find which particle instance voxels belong to
            part_labels = None
            if aligned_part_labels is not None:
                part_labels = aligned_part_labels[batch_index]

            # Assign positive/negative labels to each voxel in the image
            points_entry = output_coords[batch_index] + 0.5
            point_particles = None
            if aligned_part_labels is not None:
                point_particles = particle_ids[batch_index]
            positive, closest = self.get_ppn_positives(
                points_entry,
                points_label,
                resolution=self.resolution,
                offset=offset,
                labels=part_labels,
                label_particles=point_particles,
                max_matching_pairs=self.max_matching_pairs,
            )

            # Append
            positive_list.append(positive)
            closest_list.append(closest)
            offset += len(points_label)

        closest_indices = torch.cat(closest_list, dim=0)
        positives = torch.cat(positive_list, dim=0).long()

        # Downsample the final mask to each PPN layer, apply mask loss
        downsample = sparse.MaxPooling(2, 2, dimension=self.dimension)
        mask_tensor = sparse.SparseTensor(
            positives[:, None].float(),
            coordinates=coords_final.batch_coordinates,
        )

        dtype, device = ppn_label_points.dtype, ppn_label_points.device
        mask_losses = torch.zeros(num_layers, dtype=dtype, device=device)
        mask_accuracies = torch.zeros(
            num_layers,
            dtype=dtype,
            device=device,
        )
        mask_label_list = []
        mask_active = False
        for reverse_index in range(num_layers):
            # Narrow down outputs to this specific layer
            layer_index = num_layers - 1 - reverse_index
            coords_layer = ppn_coords[layer_index]
            scores_layer = ppn_layers[layer_index]
            scores_layer_tensor = scores_layer.torch_tensor()
            mask_features = self.align_coordinate_values(
                mask_tensor.coordinates,
                mask_tensor.features,
                coords_layer.batch_coordinates,
                f"PPN mask at layer {layer_index}",
                missing_value=0,
            )
            mask_labels = mask_features.flatten().long()

            if ppn_masks[layer_index].shape[0] != scores_layer.shape[0]:
                raise ValueError(
                    f"PPN mask and score rows differ at layer {layer_index}: "
                    f"{ppn_masks[layer_index].shape[0]} != "
                    f"{scores_layer.shape[0]}."
                )

            # If requested, store the label features in a list
            if self.return_mask_labels:
                mask_label_list.append(
                    TensorBatch(mask_labels[:, None], coords_layer.counts)
                )

            # Compute the mask weights over the whole batch, if requested
            num_points = len(scores_layer_tensor)
            mask_active = mask_active or num_points > 0
            if num_points == 0:
                mask_losses[layer_index] = scores_layer_tensor.sum() * 0.0
            else:
                mask_weight = None
                if self.balance_mask_loss:
                    mask_weight = get_class_weights(
                        mask_labels, 2, self.mask_weighting_mode
                    )

                # Compute the mask loss for this layer, increment
                mask_losses[layer_index] = self.mask_loss_fn(
                    scores_layer_tensor,
                    mask_labels,
                    weight=mask_weight,
                    reduction="mean",
                )

            # Compute the mask accuracy for this layer/batch, increment
            with torch.no_grad():
                mask_predictions = torch.argmax(
                    scores_layer_tensor,
                    dim=1,
                )
                if num_points > 0:
                    mask_accuracies[layer_index] = (
                        mask_predictions == mask_labels
                    ).sum() / num_points

            # Update the mask label for the next iteration
            if layer_index != 0:
                mask_tensor = downsample(mask_tensor)

        # Apply the other losses to the last layer only
        one = torch.tensor(1.0, dtype=dtype, device=device)
        offset_predictions = loss_points.feature("offsets").torch_tensor()
        type_logits = loss_points.feature("type_logits").torch_tensor()
        endpoint_logits = (
            loss_endpoints.feature("endpoint_logits").torch_tensor()
            if loss_endpoints is not None
            else None
        )

        # Keep every prediction head in the autograd graph even when this rank
        # has no positive sites (or no positive tracks for the endpoint head).
        # This produces real zero gradients instead of unused parameters under
        # distributed training.
        type_loss = type_logits.sum() * 0.0
        reg_loss = offset_predictions.sum() * 0.0
        end_loss = (
            endpoint_logits.sum() * 0.0
            if endpoint_logits is not None
            else type_logits.sum() * 0.0
        )
        type_acc, end_acc = one, one
        point_active = False
        endpoint_active = False
        pos_mask = torch.where(positives)[0]
        if len(pos_mask) > 0:
            # Supervise the regression and classification heads at
            # ground-truth-positive sites. Using thresholded predictions here
            # would make their supervision depend on a non-differentiable mask
            # decision and could starve these heads early in training.
            point_active = True

            # Closest ppn point label (index) to given positive point
            closest_indices = closest_indices[pos_mask]

            anchors = output_coords.torch_tensor() + 0.5
            pixel_pos = offset_predictions + anchors
            pixel_logits = type_logits

            pixel_pos = pixel_pos[pos_mask]
            pixel_logits = pixel_logits[pos_mask]

            # Type loss
            # Compute type weights over the whole batch, if requested
            type_labels = ppn_label.feature("shape").values.torch_tensor().long()
            type_weight = None
            if self.balance_type_loss:
                num_classes = pixel_logits.shape[1]
                type_weight = get_class_weights(
                    type_labels, num_classes, self.type_weighting_mode
                )

            # The closest target selected above defines both the regression
            # target and its semantic type. This keeps the two heads aligned
            # when several point labels fall within the positive radius.
            closest_type_labels = type_labels[closest_indices]
            type_loss = self.type_loss_fn(
                pixel_logits, closest_type_labels, weight=type_weight
            )

            # Compute the type accuracy
            with torch.no_grad():
                num_points = len(closest_type_labels)
                type_predictions = torch.argmax(pixel_logits, dim=1)
                type_acc = (type_predictions == closest_type_labels).sum() / num_points

            # Regression loss
            # Compute the regression loss. The offset should point to
            # the closest label point from that voxel
            point_labels = ppn_label_points
            closest_point_labels = point_labels[closest_indices]
            reg_loss = self.reg_loss_fn(pixel_pos, closest_point_labels)

            # Endpoint loss
            # If the upstream models produced endpoint predictions, apply loss.
            # Narrow the problem down to predictions closest to track points
            track_index = torch.where(closest_type_labels == TRACK_SHP)[0]
            if endpoint_logits is not None and len(track_index) > 0:
                endpoint_active = True
                # Get the end point predictions
                end_logits = endpoint_logits[pos_mask]
                end_logits = end_logits[track_index]

                # The endpoint class belongs to the same closest track target
                # used by the regression and semantic-type objectives.
                end_labels = ppn_label.feature("endpoint").values.torch_tensor().long()
                closest_end_labels = end_labels[closest_indices]
                closest_end_labels = closest_end_labels[track_index]
                end_loss = self.end_loss_fn(end_logits, closest_end_labels)

                # Compute the end point classification accuracy
                with torch.no_grad():
                    num_points = len(closest_end_labels)
                    endpoint_predictions = torch.argmax(
                        end_logits,
                        dim=1,
                    )
                    end_acc = (
                        endpoint_predictions == closest_end_labels
                    ).sum() / num_points

        # Combine the losses and accuracies
        mask_loss = torch.mean(mask_losses)
        mask_acc = torch.mean(mask_accuracies)

        loss = (
            self.mask_loss_weight * mask_loss
            + self.type_loss_weight * type_loss
            + self.reg_loss_weight * reg_loss
        )
        accuracy = (mask_acc + type_acc) / 2

        if loss_endpoints is not None:
            loss += self.endpoint_loss_weight * end_loss
            accuracy = (mask_acc + type_acc + end_acc) / 3

        # Publish metrics alongside private metadata for the parent combiner.
        # The private entry is removed before results leave the composite loss.
        result: PPNLossOutput = {
            "loss": loss,
            "accuracy": accuracy.item(),
            "mask_loss": mask_loss.item(),
            "mask_accuracy": mask_acc.item(),
            "type_loss": type_loss.item(),
            "type_accuracy": type_acc.item(),
            "reg_loss": reg_loss.item(),
            "_loss_terms": {
                "ppn_mask": LossTerm(
                    mask_loss,
                    "categorical",
                    active=mask_active,
                    scale=self.mask_loss_weight,
                ),
                "ppn_type": LossTerm(
                    type_loss,
                    "categorical",
                    active=point_active,
                    scale=self.type_loss_weight,
                ),
                "ppn_regression": LossTerm(
                    reg_loss,
                    "gaussian",
                    active=point_active,
                    scale=self.reg_loss_weight,
                ),
            },
        }

        # Add the endpoint metrics if present
        if loss_endpoints is not None:
            result["classify_endpoints_loss"] = end_loss.item()
            result["classify_endpoints_accuracy"] = end_acc.item()
            result["_loss_terms"]["ppn_endpoint"] = LossTerm(
                end_loss,
                "categorical",
                active=endpoint_active,
                scale=self.endpoint_loss_weight,
            )

        # Add the mask loss at each layer
        for layer in range(num_layers):
            result[f"mask_loss_layer_{layer}"] = mask_losses[layer]
            result[f"mask_accuracy_layer_{layer}"] = mask_accuracies[layer]

        # If needed, return the mask labels
        if self.return_mask_labels:
            result["mask_labels"] = mask_label_list[::-1]

        return result


class ExpandAs(torch.nn.Module):
    """Expand foreground scores across a sparse feature width.

    The input must contain two class scores per active site. The foreground
    score in column one is selected, optionally replaced or thresholded, and
    expanded without copying across the requested feature dimension.
    """

    def forward(
        self,
        x: sparse.SparseTensor,
        shape: Sequence[int],
        propagate_all: bool = False,
        use_binary_mask: bool = False,
        score_threshold: float = 0.5,
    ) -> sparse.SparseTensor:
        """Expand foreground scores to a target feature shape.

        Parameters
        ----------
        x : sparse.SparseTensor
            Sparse tensor with a ``(N, 2)`` score matrix.
        shape : sequence of int
            Target feature shape, typically ``(N, C)``.
        propagate_all : bool, default False
            Replace every foreground score with one.
        use_binary_mask : bool, default False
            Convert foreground scores to a boolean mask before expansion.
        score_threshold : float, default 0.5
            Foreground threshold used when ``use_binary_mask`` is true.

        Returns
        -------
        sparse.SparseTensor
            Tensor on the same coordinate map with expanded foreground
            features.

        Raises
        ------
        ValueError
            If the input does not contain exactly two score channels.
        """
        # If all features must be propagated, set all scores to 1.0
        if x.features.shape[1] != 2:
            raise ValueError("Expects a two-score tensor")
        features = x.features[:, 1:]
        if propagate_all:
            features = torch.ones_like(features)

        # Expand the features to the right dimension
        if use_binary_mask:
            features = (features > score_threshold).expand(*shape)
        else:
            features = features.expand(*shape)

        return x.replace_features(features)


class AttentionMask(torch.nn.Module):
    """Align a sparse score mask to a feature tensor and prune rejected sites.

    Sparse addition is used to form the union coordinate map before pruning,
    allowing ``x`` and ``mask`` to contain different active coordinates at the
    same tensor stride.
    """

    def __init__(self, score_threshold: float = 0.5) -> None:
        """Initialize the attention mask.

        Parameters
        ----------
        score_threshold : float, default 0.5
            Mask score above which a sparse site is retained.

        Raises
        ------
        ValueError
            If ``score_threshold`` is outside ``[0, 1]``.
        """
        # Initialize parent class
        super().__init__()

        # Pruning layer
        self.prune = sparse.Pruning()

        # Store parameters
        if not 0.0 <= score_threshold <= 1.0:
            raise ValueError("`score_threshold` must be between zero and one.")
        self.score_threshold = score_threshold

    def forward(
        self,
        x: sparse.SparseTensor,
        mask: sparse.SparseTensor,
    ) -> sparse.SparseTensor:
        """Prune features using a possibly non-aligned sparse mask.

        Parameters
        ----------
        x : sparse.SparseTensor
            Sparse feature tensor to prune.
        mask : sparse.SparseTensor
            Sparse scalar score mask at the same tensor stride.

        Returns
        -------
        sparse.SparseTensor
            Feature tensor restricted to sites above ``score_threshold``.

        Raises
        ------
        ValueError
            If the feature and mask tensor strides differ.
        """
        if x.tensor_stride != mask.tensor_stride:
            raise ValueError("Expected `x.tensor_stride == mask.tensor_stride`.")

        # Create a mask sparse tensor in x-coordinates
        mask_placeholder = sparse.SparseTensor(
            coordinates=x.coordinates,
            features=x.features.new_zeros(
                (x.features.shape[0], mask.features.shape[1])
            ),
            coordinate_manager=x.coordinate_manager,
            tensor_stride=x.tensor_stride,
            source=x,
        )

        aligned_mask = mask_placeholder + mask

        input_placeholder = sparse.SparseTensor(
            coordinates=aligned_mask.coordinates,
            features=x.features.new_zeros(
                (aligned_mask.features.shape[0], x.features.shape[1])
            ),
            coordinate_manager=x.coordinate_manager,
            tensor_stride=x.tensor_stride,
            source=x,
        )

        aligned_input = input_placeholder + x

        keep_mask = aligned_mask.features.squeeze(dim=1) > self.score_threshold
        return self.prune(aligned_input, keep_mask)


class MergeConcat(torch.nn.Module):
    """Concatenate sparse tensors after aligning their coordinate unions."""

    def forward(
        self,
        x: sparse.SparseTensor,
        other: sparse.SparseTensor,
    ) -> sparse.SparseTensor:
        """Align and concatenate two sparse tensors.

        Parameters
        ----------
        x : sparse.SparseTensor
            First sparse feature tensor.
        other : sparse.SparseTensor
            Second sparse feature tensor at the same tensor stride.

        Returns
        -------
        sparse.SparseTensor
            Tensor defined on the coordinate union with concatenated features.

        Raises
        ------
        ValueError
            If the tensor strides differ.
        """
        if x.tensor_stride != other.tensor_stride:
            raise ValueError("Expected `x.tensor_stride == other.tensor_stride`.")
        if torch.equal(x.coordinates, other.coordinates):
            return x.replace_features(torch.cat((other.features, x.features), dim=1))

        # Create a placeholder tensor with x.coordinates coordinates
        other_placeholder = sparse.SparseTensor(
            coordinates=x.coordinates,
            features=x.features.new_zeros(
                (x.features.shape[0], other.features.shape[1])
            ),
            coordinate_manager=x.coordinate_manager,
            tensor_stride=x.tensor_stride,
            source=x,
        )

        # Set placeholder values with other.features features by performing
        # sparse tensor addition.
        aligned_other = other_placeholder + other

        # Sparse union operations may order the same coordinates differently
        # depending on operand order. Query the input explicitly in the union
        # order before concatenating features on a single coordinate map.
        aligned_input_features = x.features_at_coordinates(aligned_other.coordinates)
        return aligned_other.replace_features(
            torch.cat((aligned_other.features, aligned_input_features), dim=1)
        )


class GhostMask(sparse.Network):
    """Downsample a ghost mask to match a sparse feature resolution.

    Repeated stride-two max pooling preserves a site as non-ghost when any
    contributing finer-resolution site is non-ghost.
    """

    def __init__(self, dimension: int = 3) -> None:
        """Initialize the mask downsampler.

        Parameters
        ----------
        dimension : int, default 3
            Number of spatial dimensions.

        Raises
        ------
        ValueError
            If ``dimension`` is not positive.
        """
        # Initialize parent class
        super().__init__(dimension)

        # Initialize the downsampler
        if dimension < 1:
            raise ValueError(f"`dimension` must be positive, got {dimension}.")
        self.downsample = sparse.MaxPooling(2, 2, dimension=dimension)

        # Set the layer in evaluation mode (no gradients)
        self.eval()

    def forward(
        self,
        ghost_mask: sparse.SparseTensor,
        premask_tensor: sparse.SparseTensor,
    ) -> sparse.SparseTensor:
        """Downsample a ghost mask to the target tensor stride.

        Parameters
        ----------
        ghost_mask : sparse.SparseTensor
            Mask defined at tensor stride one.
        premask_tensor : sparse.SparseTensor
            Feature tensor whose stride determines the target resolution.

        Returns
        -------
        sparse.SparseTensor
            Ghost mask downsampled to ``premask_tensor.tensor_stride``.

        Raises
        ------
        ValueError
            If the target stride is not a positive power of two.
        """
        with torch.no_grad():
            factor = premask_tensor.tensor_stride[0]
            if factor < 1 or factor & (factor - 1):
                raise ValueError(
                    "Ghost-mask downsampling requires a positive power-of-two "
                    f"tensor stride, got {factor}."
                )
            while factor > 1:
                ghost_mask = self.downsample(ghost_mask)
                factor //= 2

            return ghost_mask

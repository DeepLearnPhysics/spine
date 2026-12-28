"""Centralize all methods associated with a machine-learning model."""

from __future__ import annotations

import glob
import os
import warnings
from collections.abc import Mapping
from copy import deepcopy
from typing import Any

import numpy as np

from spine.config.factory import resolve_module_provider
from spine.data import (
    ClusterLabelBatch,
    EdgeIndexBatch,
    IndexBatch,
    TensorBatch,
    TensorBatchConvertible,
)
from spine.logging import logger
from spine.model.optim.factory import lr_sched_factory, optim_factory
from spine.utils.conditional import TORCH_AVAILABLE, torch
from spine.utils.file import make_shared_directory
from spine.utils.stopwatch import StopwatchManager

from .checkpoint import (
    CHECKPOINT_FORMAT_VERSION,
    CheckpointManifest,
    promote_checkpoint,
    save_checkpoint,
)
from .common.gradient import GradientTracker
from .execution import (
    bind_backend,
    enable_mixed_backbone,
    precision_scope,
    validate_precision,
)
from .factories import model_factory


class ModelManager:
    """Groups all relevant functions to construct a model and its loss."""

    precision: str | None = None
    sparse_backend: str = "minkowski"
    scaler: Any = None

    def __init__(
        self,
        name: str | None = None,
        modules: Mapping[str, Any] | None = None,
        network_input: Mapping[str, str] | None = None,
        loss_input: Mapping[str, str] | None = None,
        weight_path: str | None = None,
        weight_list: str | None = None,
        train: Mapping[str, Any] | None = None,
        to_numpy: bool = False,
        time_dependent_loss: bool = False,
        dtype: str = "float32",
        distributed: bool = False,
        rank: int | None = None,
        detect_anomaly: bool = False,
        find_unused_parameters: bool = False,
        iter_per_epoch: int | None = None,
        provider: str | None = None,
        sparse_backend: str | None = None,
        precision: str | None = None,
    ) -> None:
        """Process the model configuration.

        Parameters
        ----------
        name : str, optional
            Deprecated alias for `provider`.
        provider : str, optional
            Model implementation registered in spine.model.factories.
        sparse_backend : str, optional
            Process-wide sparse implementation to bind before model discovery.
        precision : str, optional
            Model compute policy, independent of input and parameter dtype.
        modules : dict
            Dictionary of modules that make up the model. Top-level blocks
            ending in ``_loss`` are passed only to the loss constructor.
        network_input : List[str]
            List of keys of parsed objects to input into the model forward
        loss_input : List[str], optional
            List of keys of parsed objects to input into the loss forward
        weight_path : str, optional
            Path to global model weights to load
        weight_list : str, optional
            Path to a text file containing a list of weight file paths to load
        to_numpy : int, default False
            Cast model output to numpy ndarray
        time_dependent_loss : bool, default False
            Handle time-dependent loss terms such as KL-divergence annealing.
        train : dict, default None
            Training regimen configuration
        dtype : str, default 'float32'
            Data type of the model parameters and input data
        distributed : bool, default False
            Whether the model is part of a distributed training process
        rank : int, optional
            Process rank in a torch distributed process
        detect_anomaly : bool, default False
            Whether to attempt to detect a torch anomaly
        find_unused_parameters : bool, default False
            Attempts to detect unused model parameters in the forward pass
        iter_per_epoch : int, optional
            Number of iterations per epoch (relevant for training)
        """
        selectors = {}
        if name is not None:
            selectors["name"] = name
        if provider is not None:
            selectors["provider"] = provider
        name = resolve_module_provider(selectors)
        if name is None:
            raise ValueError("Model configuration requires `provider`.")

        # Check that torch is available for model operations
        if not TORCH_AVAILABLE:
            raise ImportError(
                "PyTorch is required to use the model manager. "
                "Use the released SPINE container or install a compatible "
                "PyTorch ecosystem manually."
            )

        if not isinstance(modules, Mapping):
            raise TypeError(
                "`modules` must be a mapping of model configuration blocks."
            )
        if not isinstance(network_input, Mapping):
            raise TypeError(
                "`network_input` must map model argument names to data product keys."
            )
        if loss_input is not None and not isinstance(loss_input, Mapping):
            raise TypeError(
                "`loss_input` must map loss argument names to data product keys."
            )
        if train is not None and not loss_input:
            raise ValueError("Training requires a non-empty `loss_input` mapping.")
        if train is not None and weight_list is not None:
            raise ValueError("`weight_list` is only supported for inference.")

        # Save parameters
        self.train: bool = train is not None
        self.to_numpy = to_numpy
        self.time_dependent = time_dependent_loss
        try:
            self.dtype = getattr(torch, dtype)
        except AttributeError as err:
            raise ValueError(f"Unknown PyTorch dtype `{dtype}`.") from err
        self.distributed = distributed
        self.rank = rank  # Global rank (process ID in distributed group)
        self.main_process = rank is None or rank == 0
        self.checkpoint_validation: dict[str, Any] | None = None
        self.checkpoint_manifest: dict[str, Any] | None = None
        self.checkpoint_config: dict[str, Any] | None = None
        self.checkpoint_datasets: dict[str, Any] | None = None
        self.checkpoint_runtime_state: dict[str, Any] | None = None
        self.resume_training = False
        self.strict_resume = False
        self.load_training_progress = True
        self.configured_weight_path = weight_path
        self.start_epoch: float | None = 0.0
        self.gradient_tracker: GradientTracker | None = None

        # Determine device: use current_device() which setup_ddp() already configured
        if self.rank is None:
            self.device = "cpu"
            self.device_id = None
        else:
            # In distributed mode, setup_ddp() already called torch.cuda.set_device(local_rank)
            # This ensures we use the correct local GPU index, not global rank
            self.device_id = torch.cuda.current_device()
            self.device = f"cuda:{self.device_id}"

        # Initialize the timers and the configuration dictionary
        self.watch = StopwatchManager()
        self.watch.initialize("forward")
        if self.train:
            self.watch.initialize("backward")

        # If anomaly detection is requested, set it
        if detect_anomaly:
            torch.autograd.set_detect_anomaly(True, check_nan=True)

        # Preserve the complete configuration for checkpoint loading/freezing,
        # and pass a sanitized copy to the model implementations.
        self.model_name = name
        self.model_cfg = deepcopy(modules)
        model_modules = self.clean_config(modules)
        network_modules = self.select_network_modules(model_modules)

        # Initialize the model network and loss functions
        self.sparse_backend = bind_backend(sparse_backend)
        self.precision = precision
        validate_precision(
            precision, self.sparse_backend, dtype, self.device_id is not None
        )
        if precision == "tf32" and torch.cuda.get_device_capability()[0] < 8:
            raise ValueError("TF32 requires an Ampere or newer CUDA GPU.")
        logger.info(
            "Sparse backend: %s, precision: %s",
            self.sparse_backend,
            precision or "default",
        )
        net_cls, loss_cls = model_factory(name)
        try:
            self.net = net_cls(**network_modules)
            self.net.to(device=self.device, dtype=self.dtype)
        except Exception as err:
            msg = f"Failed to instantiate {net_cls}"
            raise type(err)(f"{err}\n{msg}")

        self.loss_fn = None
        if loss_input is not None:
            if loss_cls is None:
                raise ValueError(f"Model `{name}` does not define a loss.")
            try:
                self.loss_fn = loss_cls(**model_modules)
                self.loss_fn.to(device=self.device, dtype=self.dtype)
            except Exception as err:
                msg = f"Failed to instantiate {loss_cls}"
                raise type(err)(f"{err}\n{msg}")

        if precision == "fp16":
            enable_mixed_backbone(self.net)
            if self.train:
                self.scaler = torch.amp.GradScaler("cuda", init_scale=512)

        # If requested, initialize the training process
        if train is not None:
            self.initialize_train(**train, iter_per_epoch=iter_per_epoch)
        else:
            self.net.eval()

        # If requested, freeze some/all the model weights
        self.freeze_weights()
        self._validate_trainable_parameters()
        if (
            self.train
            and self.gradient_tracking_config is not None
            and self.gradient_tracking_config is not False
        ):
            # Resolve names after configured freezes, but before DDP adds its
            # implementation-specific ``module`` namespace.
            self.gradient_tracker = GradientTracker.from_modules(
                {"network": self.net, "loss": self.loss_fn},
                self.gradient_tracking_config,
            )

        # Parse the list of weight files to consider for loading
        self.weight_path = weight_path
        if weight_path is not None:
            # If a path is provided, check if it is an simple path or a wildcard pattern
            if weight_list is not None:
                raise ValueError("Cannot specify both `weight_path` and `weight_list`.")
            if not os.path.isfile(weight_path):
                if self.train or not glob.glob(weight_path):
                    raise ValueError(f"Weight file not found: {weight_path}")
                self.weight_path = glob.glob(weight_path)

        elif weight_list is not None:
            with open(weight_list, "r", encoding="utf-8") as f:
                self.weight_path = [line.strip() for line in f if line.strip()]
                if not self.weight_path:
                    raise ValueError(f"No weight paths found in {weight_list}.")

        # Load the weights only if a single weight file is provided. If multiple weight
        # files are provided, the loading will be handled in a loop in the main driver.
        if self.weight_path is None or isinstance(self.weight_path, str):
            self.load_weights(self.weight_path)

        # If the execution is distributed, wrap with DDP
        if self.distributed:
            self.net = torch.nn.parallel.DistributedDataParallel(
                self.net,
                device_ids=[self.device_id],
                output_device=self.device_id,
                find_unused_parameters=find_unused_parameters,
            )
            if self.loss_fn is not None and any(
                parameter.requires_grad for parameter in self.loss_fn.parameters()
            ):
                # Adaptive objectives participate in gradient synchronization
                # just like network parameters, but remain a separate module.
                self.loss_fn = torch.nn.parallel.DistributedDataParallel(
                    self.loss_fn,
                    device_ids=[self.device_id],
                    output_device=self.device_id,
                    find_unused_parameters=find_unused_parameters,
                )

        # Store independent copies of the input mappings.
        self.input_dict = dict(network_input)
        self.loss_dict = None if loss_input is None else dict(loss_input)

    def initialize_train(
        self,
        optimizer: Mapping[str, Any],
        weight_prefix: str = "snapshot",
        restore_optimizer: bool = False,
        resume: bool | None = None,
        save_step: int | None = None,
        save_epoch: float | None = None,
        lr_scheduler: Mapping[str, Any] | None = None,
        iter_per_epoch: int | None = None,
        scheduler_resume: str = "restore",
        gradient_tracking: bool | Mapping[str, Any] | None = None,
    ) -> None:
        """Initialize the training regimen.

        Parameters
        ----------
        optimizer : dict
            Configuration of the optimizer
        weight_prefix : str, default 'snapshot'
            Path + name of the weight file prefix
        save_step : int, optional
            Number of iterations before recording the model weights
        save_epoch : float, optional
            Fraction of epoch to train on before recording the model weights
        restore_optimizer : bool, default False
            Whether to resume the complete available training state from a
            checkpoint. Retained as a backward-compatible spelling of
            ``resume=True``.
        resume : bool, optional
            Whether to restore optimizer, scheduler, RNG, loader and progress
            state. Explicit ``False`` loads parameters only and starts a new
            training process. When omitted, a configured global weight path
            enables automatic resume.
        lr_scheduler : dict, optional
            Learning-rate scheduler configuration. Manager-owned ``interval``
            and optional ``monitor`` keys select optimizer-step-, epoch-, or
            validation-bound updates. The interval should be stated
            explicitly; omitting it temporarily retains the historical
            optimizer-step behavior with a migration warning.
        iter_per_epoch : int, optional
            Number of iterations per epoch (relevant for training)
        scheduler_resume : {"restore", "restart"}, default "restore"
            Scheduler policy when resuming training. ``restore`` loads the
            scheduler checkpoint state. ``restart`` preserves optimizer tensor
            state but reapplies the configured optimizer parameter-group values
            and starts the configured scheduler from its initial state.
        gradient_tracking : bool or mapping, optional
            Enable post-backward gradient diagnostics. A mapping accepts a
            positive ``interval``, an ``include_global`` flag, named glob
            ``groups``, prefix-based ``auto_groups`` and a list of ``metrics``.
            Canonical parameter names begin with ``network.`` or ``loss.``.
        """
        # Turn train on
        self.train = True
        self.net.train()

        # Store parameters
        self.weight_prefix = weight_prefix
        if resume is not None and not isinstance(resume, bool):
            raise TypeError("Training `resume` must be a boolean.")
        if not isinstance(scheduler_resume, str):
            raise TypeError("Training `scheduler_resume` must be a string.")
        if scheduler_resume not in {"restore", "restart"}:
            raise ValueError(
                "Training `scheduler_resume` must be 'restore' or 'restart'."
            )
        if resume is False and restore_optimizer:
            raise ValueError("Cannot combine `resume: false` with `restore_optimizer`.")

        # Omitted resume policy continues a configured global checkpoint.
        auto_resume = (
            resume is None and getattr(self, "configured_weight_path", None) is not None
        )
        if resume is None:
            self.resume_training = restore_optimizer or auto_resume
        else:
            self.resume_training = resume

        # Explicit resume remains strict; automatic legacy recovery may degrade.
        self.strict_resume = restore_optimizer or resume is True
        if (
            self.strict_resume
            and hasattr(self, "configured_weight_path")
            and self.configured_weight_path is None
        ):
            raise ValueError("Explicit resume requires a global `weight_path`.")
        self.restore_optimizer = self.resume_training
        self.load_training_progress = resume is not False
        self.scheduler_resume = scheduler_resume
        if gradient_tracking is not None and not isinstance(
            gradient_tracking, (bool, Mapping)
        ):
            raise TypeError(
                "Training `gradient_tracking` must be a boolean or mapping."
            )
        self.gradient_tracking_config = gradient_tracking
        if scheduler_resume == "restart" and lr_scheduler is None:
            raise ValueError("`scheduler_resume: restart` requires `lr_scheduler`.")

        # Store the saving parameters
        if save_step is not None and save_epoch is not None:
            raise ValueError("Cannot specify both `save_step` and `save_epoch`.")

        self.save_step = save_step
        if save_epoch is not None:
            # Convert the save epoch to a save step
            if iter_per_epoch is None:
                raise ValueError("`save_epoch` requires `iter_per_epoch`.")
            self.save_step = max(1, int(save_epoch * iter_per_epoch))
        if self.save_step is not None:
            self.watch.initialize("save")

        # Make a directory for the weight files, if need be
        save_dir = os.path.dirname(weight_prefix)
        if save_dir and not os.path.isdir(save_dir):
            make_shared_directory(save_dir, parents=True, exist_ok=True)

        # Initialize the optimizer. Trainable objective parameters use a
        # separate no-decay group: regularizing uncertainty variables through
        # optimizer weight decay would change the intended likelihood.
        loss_parameters = []
        loss_fn = getattr(self, "loss_fn", None)
        if loss_fn is not None:
            loss_parameters = [
                parameter
                for parameter in loss_fn.parameters()
                if parameter.requires_grad
            ]
        parameters: Any = self.net.parameters()
        if loss_parameters:
            parameters = [
                {"params": list(self.net.parameters())},
                {"params": loss_parameters, "weight_decay": 0.0},
            ]
        self.optimizer = optim_factory(optimizer, parameters)

        # Initialize the learning-rate scheduler and its trigger policy.
        self.lr_scheduler = None
        self.lr_scheduler_interval = "step"
        self.lr_scheduler_monitor = None
        self._scheduler_restart_param_groups = None
        if lr_scheduler is not None:
            if not isinstance(lr_scheduler, Mapping):
                raise TypeError("`lr_scheduler` must be a mapping.")
            scheduler_cfg = deepcopy(dict(lr_scheduler))
            interval = scheduler_cfg.pop("interval", None)
            if interval is None:
                warnings.warn(
                    "Learning-rate scheduler `interval` was not specified; "
                    "defaulting to the historical `step` cadence. Set "
                    "`interval` explicitly because it will become mandatory "
                    "in the next major release.",
                    FutureWarning,
                    stacklevel=2,
                )
                interval = "step"
            elif interval == "checkpoint":
                warnings.warn(
                    "Learning-rate scheduler `interval: checkpoint` is "
                    "deprecated; use `interval: validation`.",
                    FutureWarning,
                    stacklevel=2,
                )
                interval = "validation"

            self.lr_scheduler_interval = interval
            self.lr_scheduler_monitor = scheduler_cfg.pop("monitor", None)
            if self.lr_scheduler_interval not in {"step", "epoch", "validation"}:
                raise ValueError(
                    "Learning-rate scheduler `interval` must be 'step', "
                    "'epoch' or 'validation'."
                )
            if (
                self.lr_scheduler_monitor is not None
                and self.lr_scheduler_interval != "validation"
            ):
                raise ValueError(
                    "A monitored learning-rate scheduler requires "
                    "`interval: validation`."
                )
            self.lr_scheduler = lr_sched_factory(scheduler_cfg, self.optimizer)

            # Optimizer.load_state_dict restores saved hyperparameters as well as
            # tensor state. Keep the freshly configured group values so an
            # explicit scheduler restart can restore its true initial conditions.
            param_groups = getattr(self.optimizer, "param_groups", None)
            if param_groups is not None:
                self._scheduler_restart_param_groups = [
                    {
                        key: deepcopy(value)
                        for key, value in group.items()
                        if key != "params"
                    }
                    for group in param_groups
                ]

    def __call__(
        self,
        data: Mapping[str, Any],
        iteration: int | None = None,
        epoch: float | None = None,
    ) -> dict[str, Any]:
        """Calls the forward (and backward) function on a batch of data.

        Parameters
        ----------
        data : dict
            Dictionary of input data product keys which each map to its
            associated batched data product
        iteration : int, optional
            Iteration number (relevant for training)
        epoch : float, optional
            Epoch fractional count (relevant for training)

        Returns
        -------
        dict
            Dictionary of model and loss outputs
        """
        # Reset active stopwatches
        self.watch.reset_if_active()

        # Validate training-owned inputs before changing optimizer state
        if self.train:
            if iteration is None:
                raise ValueError(
                    "Must provide iteration information when training a model."
                )
            self.optimizer.zero_grad(set_to_none=True)

        # Run the model forward
        self.watch.start("forward")
        result = self.forward(data, iteration)
        self.watch.stop("forward")

        # If training, run the backward pass and update the weights
        if self.train:
            if "loss" not in result:
                raise RuntimeError("Every trainable model must return a `loss` value.")
            self.watch.start("backward")
            gradient_metrics = self.backward(result["loss"], iteration)
            result.update(gradient_metrics)
            self.watch.stop("backward")

        # The driver owns checkpoint boundaries so it can validate these
        # weights before timing and serializing the associated checkpoint.

        # If requested, cast the result dictionary to numpy
        if self.to_numpy:
            self.cast_to_numpy(result)

        return result

    def evaluate(
        self,
        data: Mapping[str, Any],
        iteration: int | None = None,
    ) -> dict[str, Any]:
        """Evaluate one batch without gradients or parameter updates.

        The manager temporarily switches the network and loss to evaluation
        mode, then restores their training state before returning. This allows
        validation to reuse the exact in-memory model, including its DDP
        wrapper, without constructing or reloading a second model.

        Parameters
        ----------
        data : mapping
            Validation batch containing the configured network and loss inputs.
        iteration : int, optional
            Current training iteration, forwarded to time-dependent losses.

        Returns
        -------
        dict
            Model and loss outputs for the validation batch.
        """
        # Record manager/module modes before temporarily entering evaluation
        was_training = self.train
        net_training = self.net.training
        loss_training = self.loss_fn.training if self.loss_fn is not None else None

        # Disable training behavior in the manager, network and loss module
        self.train = False
        self.net.eval()
        if self.loss_fn is not None:
            self.loss_fn.eval()

        # Run without gradients, restoring every mode even if forwarding fails
        try:
            with torch.no_grad():
                result = self.forward(data, iteration)
        finally:
            self.train = was_training
            self.net.train(net_training)
            if self.loss_fn is not None and loss_training is not None:
                self.loss_fn.train(loss_training)

        # Apply the ordinary output conversion after leaving evaluation mode
        if self.to_numpy:
            self.cast_to_numpy(result)

        return result

    def should_save(self, iteration: int) -> bool:
        """Return whether an iteration is a configured checkpoint boundary.

        Parameters
        ----------
        iteration : int
            Global zero-based training iteration.

        Returns
        -------
        bool
            Whether the iteration completes a configured save period counted
            from global iteration zero, including across training resumes.
        """
        return self.save_step is not None and ((iteration + 1) % self.save_step) == 0

    @classmethod
    def clean_config(cls, config: Any) -> Any:
        """Remove model loading/freezing keys from all level of a dictionary.

        This is used to remove the weight loading/freezing from the input
        configuration before it is fed to the model/loss classes.

        Parameters
        ----------
        config : Mapping
            Dictionary to copy and sanitize

        Returns
        -------
        object
            Deep copy of the configuration without manager-only keys
        """
        config = deepcopy(config)
        keys = ["model_name", "weight_path", "freeze_weights"]
        if isinstance(config, dict):
            for k in keys:
                config.pop(k, None)
            for key, val in config.items():
                config[key] = cls.clean_config(val)
        elif isinstance(config, list):
            config = [cls.clean_config(val) for val in config]

        return config

    @staticmethod
    def select_network_modules(config: Mapping[str, Any]) -> dict[str, Any]:
        """Exclude top-level loss blocks from network configuration.

        Loss constructors receive the complete module configuration because
        they may depend on both model structure and loss-specific settings.
        Network constructors receive only blocks that do not end in
        ``"_loss"``. The shared ``loss_balancing`` policy is likewise owned
        exclusively by objective constructors.
        """
        return {
            module_name: module_cfg
            for module_name, module_cfg in config.items()
            if not module_name.endswith("_loss") and module_name != "loss_balancing"
        }

    def freeze_weights(self) -> None:
        """Freeze the weights of certain model components.

        Breadth-first search for `freeze_weights` parameters in the model
        configuration. If `freeze_weights` is `True` under a module block,
        `requires_grad` is set to `False` for its parameters. The batch
        normalization and dropout layers are set to evaluation mode.
        """
        # Loop over all the module blocks in the model configuration
        module_items = list(self.model_cfg.items())
        while len(module_items) > 0:
            # Get the module name and its configuration block
            module, config = module_items.pop()

            # If the module is to be frozen, apply
            if config.get("freeze_weights", False):
                # Fetch the module name to be found in the state dictionary
                model_name = config.get("model_name", module)

                # Set BN and DO layers to evaluation mode
                getattr(self.net, module).eval()

                # Freeze all the weights of this module
                count = 0
                for name, param in self.net.named_parameters():
                    if module in name:
                        key = name.replace(f".{module}.", f".{model_name}.")
                        if key in self.net.state_dict().keys():
                            param.requires_grad = False
                            count += 1

                # Throw if no weights were found to freeze
                if not count:
                    raise ValueError(
                        f"Could not find any weights to freeze for {module}"
                    )

                logger.info("Froze %d weights in module %s", count, module)

            # Keep the BFS going by adding the nested blocks
            for key in config:
                if isinstance(config[key], dict):
                    module_items.append((key, config[key]))

    def _validate_trainable_parameters(self) -> None:
        """Ensure training has at least one parameter eligible for updates.

        Parameter ``requires_grad`` flags are authoritative here because this
        check runs after every configured module has been frozen. Inspecting
        the configuration or optimizer instead could include weights that were
        subsequently frozen or miss parameters frozen directly by a model.

        Raises
        ------
        ValueError
            If training is enabled but every network parameter is frozen.
        """
        if self.train and not any(
            param.requires_grad for param in self.net.parameters()
        ):
            raise ValueError(
                "Training requires at least one model parameter with "
                "`requires_grad=True`, but all model weights are frozen. "
                "Use inference mode or unfreeze at least one model component."
            )

    def _unwrapped_loss(self) -> torch.nn.Module | None:
        """Return the objective module underneath an optional DDP wrapper.

        Checkpoint state belongs to the underlying loss module. Keeping this
        detail in one helper prevents DDP's ``module.`` namespace from leaking
        into saved loss-state keys.

        Returns
        -------
        torch.nn.Module or None
            Configured loss module without its distributed wrapper, or
            ``None`` when the manager has no loss.
        """
        loss_fn = getattr(self, "loss_fn", None)
        if loss_fn is None:
            return None
        return getattr(loss_fn, "module", loss_fn)

    def load_weights(self, full_weight_path: str | None) -> None:
        """Load the weights of certain model components.

        Breadth-first search for `weight_path` parameters in the model
        configuration. If 'weight_path' is found under a module block,
        the weights are loaded for its parameters.

        If a `weight_path` is not found for a given module, load the overall
        weights from `weight_path` under `trainval` for that module instead.

        Parameters
        ----------
        full_weight_path : str
            Path to the weights for the full model
        """
        # If a general model path is provided, add it to the loading list first.
        # The request provenance, rather than its module name, determines
        # whether this is a full-model restore or a scoped module import.
        weight_paths: list[tuple[str, str, str | None, bool]] = []
        if full_weight_path:
            weight_paths = [(self.model_name, full_weight_path, "", True)]

        # Find the list of sub-module weights to subsequently load
        module_items = list(self.model_cfg.items())
        while len(module_items) > 0:
            module, config = module_items.pop()
            if config.get("weight_path", "") != "":
                # An omitted model name permits automatic detection of either
                # a full-chain namespace or a standalone model checkpoint.
                model_name = config.get("model_name")
                weight_paths.append(
                    (
                        module,
                        config["weight_path"],
                        model_name,
                        False,
                    )
                )
            for key in config:
                if isinstance(config[key], dict):
                    module_items.append((key, config[key]))

        # If no pre-trained weights are requested, nothing to do here
        self.start_iteration = 0
        self.start_epoch = 0.0
        self.checkpoint_manifest = None
        self.checkpoint_config = None
        self.checkpoint_datasets = None
        self.checkpoint_runtime_state = None
        self.checkpoint_validation = None
        self.loaded_weight_keys: set[str] = set()
        self.loaded_weight_sources: list[dict[str, Any]] = []
        if not weight_paths:
            return

        # DDP checkpoints use the unwrapped network state. This also permits
        # loading another checkpoint after an inference model has been wrapped.
        net = (
            getattr(self.net, "module", self.net)
            if getattr(self, "distributed", False)
            else self.net
        )

        # Resolve and validate every request before mutating the network. This
        # prevents a malformed later request from leaving a partially composed
        # model behind.
        resolved_weights = []
        for module, weight_path, model_name, is_full_model in weight_paths:
            # Module-level weight paths must resolve to a single checkpoint.
            if not os.path.isfile(weight_path):
                raise ValueError(
                    "Weight file not found for module " f"{module}: {weight_path}"
                )

            logger.info(
                "Resolving %s weights for module %s from %s...",
                "full-model" if is_full_model else "scoped",
                module,
                weight_path,
            )
            with open(weight_path, "rb") as f:
                # Read checkpoint
                try:
                    checkpoint = torch.load(
                        f, map_location=self.device, weights_only=True
                    )
                except TypeError as err:
                    if "weights_only" not in str(err):
                        raise
                    f.seek(0)
                    checkpoint = torch.load(f, map_location=self.device)
                checkpoint_state = checkpoint["state_dict"]

            if (
                is_full_model
                and self.train
                and getattr(self, "restore_optimizer", False)
                and "optimizer" in checkpoint
            ):
                saved = checkpoint.get("sparse_backend", "minkowski")
                current = self.sparse_backend
                if saved != current:
                    raise ValueError(
                        f"Cannot resume optimizer state from {saved} on {current}. "
                        "Use resume: false to load model weights only."
                    )

            net_state = net.state_dict()
            destination_name = "<root>"
            if is_full_model:
                # Full checkpoints always use the destination namespace
                # exactly; namespace tolerance is intentionally scoped to
                # module-level imports.
                destination_keys = {name: name for name in net_state}
                source_names = ("",)
            else:
                prefix = f"{module}."
                child_names = {name for name, _ in net.named_children()}
                if module in child_names:
                    destination_keys = {
                        name: name[len(prefix) :]
                        for name in net_state
                        if name.startswith(prefix)
                    }
                    destination_name = prefix[:-1]
                elif module == self.model_name:
                    destination_keys = {name: name for name in net_state}
                    destination_name = "<root>"
                else:
                    raise ValueError(
                        f"Could not find destination module `{module}` in "
                        f"model `{self.model_name}`."
                    )
                if not destination_keys:
                    raise ValueError(
                        f"Destination module `{module}` does not contain any "
                        "parameters or persistent buffers."
                    )

                # An explicit model_name is strict. Otherwise tolerate the two
                # useful checkpoint layouts: a full-chain module prefix and a
                # standalone root namespace.
                source_names = (model_name,) if model_name is not None else (module, "")

            candidate_states = []
            for source_name in source_names:
                candidate_state = {}
                candidate_missing = []
                for name, local_name in destination_keys.items():
                    key = f"{source_name}.{local_name}" if source_name else local_name
                    if key in checkpoint_state:
                        candidate_state[name] = checkpoint_state[key]
                    else:
                        candidate_missing.append((name, key))
                candidate_states.append(
                    (source_name, candidate_state, candidate_missing)
                )

            complete = [candidate for candidate in candidate_states if not candidate[2]]
            if len(complete) > 1:
                reference = complete[0][1]
                equivalent = all(
                    all(
                        torch.equal(reference[key], candidate[1][key])
                        for key in reference
                    )
                    for candidate in complete[1:]
                )
                if not equivalent:
                    namespaces = [name or "<root>" for name, _, _ in complete]
                    raise ValueError(
                        f"Checkpoint namespaces {namespaces} both completely "
                        f"match module `{module}` but contain different values. "
                        "Set `model_name` explicitly to select one."
                    )

            selected = complete[0] if complete else candidate_states[0]
            selected_name, state_dict, missing_keys = selected

            if missing_keys:
                logger.critical("These necessary parameters could not be found:")
                for name, key in missing_keys:
                    logger.critical("Parameter %s is missing for %s.", key, name)
                raise ValueError(
                    "To be loaded, a set of weights must provide all "
                    "necessary parameters."
                )

            # Validate structural compatibility up front. PyTorch otherwise
            # copies earlier tensors before reporting a later shape mismatch.
            for name, value in state_dict.items():
                target = net_state[name]
                if not isinstance(value, torch.Tensor):
                    raise TypeError(
                        f"Checkpoint parameter `{name}` is not a tensor "
                        f"(got {type(value).__name__})."
                    )
                if value.shape != target.shape:
                    raise ValueError(
                        f"Checkpoint parameter `{name}` has shape "
                        f"{tuple(value.shape)}, expected {tuple(target.shape)}."
                    )
                compatible_dtype = (
                    value.is_floating_point() == target.is_floating_point()
                    and value.is_complex() == target.is_complex()
                    and (value.is_floating_point() or value.dtype == target.dtype)
                )
                if not compatible_dtype:
                    raise ValueError(
                        f"Checkpoint parameter `{name}` has incompatible dtype "
                        f"{value.dtype}, expected {target.dtype}."
                    )

            # Resolve trainable objective state before mutating either module.
            # Like network state, exact resumes require a complete structural
            # match; weights-only initialization may start a new balancer.
            loss_state_dict = None
            if is_full_model:
                loss_fn = self._unwrapped_loss()
                expected_loss_state = {} if loss_fn is None else loss_fn.state_dict()
                checkpoint_loss_state = checkpoint.get("loss_state_dict")
                strict_resume = getattr(
                    self,
                    "strict_resume",
                    getattr(self, "restore_optimizer", False),
                )
                if expected_loss_state and checkpoint_loss_state is None:
                    if self.train and strict_resume:
                        raise KeyError(
                            "Cannot resume training: checkpoint has no trainable "
                            "loss state."
                        )
                    if self.train and getattr(self, "resume_training", False):
                        warnings.warn(
                            "Checkpoint has no trainable loss state; adaptive "
                            "loss balancing will restart from its configured "
                            "initialization.",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                elif checkpoint_loss_state is not None:
                    if loss_fn is None or not expected_loss_state:
                        if self.train and strict_resume:
                            raise ValueError(
                                "Checkpoint contains trainable loss state but "
                                "the configured objective does not."
                            )
                    else:
                        if not isinstance(checkpoint_loss_state, Mapping):
                            raise TypeError(
                                "Checkpoint trainable loss state must be a mapping."
                            )
                        expected_keys = set(expected_loss_state)
                        checkpoint_keys = set(checkpoint_loss_state)
                        if checkpoint_keys != expected_keys:
                            missing = sorted(expected_keys - checkpoint_keys)
                            extra = sorted(checkpoint_keys - expected_keys)
                            raise ValueError(
                                "Checkpoint loss state does not match the "
                                f"configured objective; missing={missing}, "
                                f"extra={extra}."
                            )
                        for name, value in checkpoint_loss_state.items():
                            target = expected_loss_state[name]
                            if not isinstance(value, torch.Tensor):
                                raise TypeError(
                                    f"Checkpoint loss parameter `{name}` is not "
                                    f"a tensor (got {type(value).__name__})."
                                )
                            if value.shape != target.shape:
                                raise ValueError(
                                    f"Checkpoint loss parameter `{name}` has "
                                    f"shape {tuple(value.shape)}, expected "
                                    f"{tuple(target.shape)}."
                                )
                            compatible_dtype = (
                                value.is_floating_point() == target.is_floating_point()
                                and value.is_complex() == target.is_complex()
                                and (
                                    value.is_floating_point()
                                    or value.dtype == target.dtype
                                )
                            )
                            if not compatible_dtype:
                                raise ValueError(
                                    f"Checkpoint loss parameter `{name}` has "
                                    f"dtype {value.dtype}, expected {target.dtype}."
                                )
                        loss_state_dict = checkpoint_loss_state

            resolved_weights.append(
                {
                    "module": module,
                    "path": weight_path,
                    "source_name": selected_name,
                    "is_full_model": is_full_model,
                    "checkpoint": checkpoint,
                    "state_dict": state_dict,
                    "loss_state_dict": loss_state_dict,
                    "destination_name": destination_name,
                    "unexpected_keys": (
                        tuple(sorted(set(checkpoint_state) - set(state_dict)))
                        if is_full_model
                        else ()
                    ),
                }
            )

        # Every request is now complete and structurally compatible. Apply
        # weights in configuration order, preserving intentional overrides.
        for resolved in resolved_weights:
            module = resolved["module"]
            weight_path = resolved["path"]
            model_name = resolved["source_name"]
            is_full_model = resolved["is_full_model"]
            checkpoint = resolved["checkpoint"]
            state_dict = resolved["state_dict"]
            logger.info(
                "Restoring %d tensors from namespace %s into %s...",
                len(state_dict),
                model_name or "<root>",
                resolved["destination_name"],
            )

            # This mapping contains exactly the validated destination keys.
            net.load_state_dict(state_dict, strict=False)
            if resolved["unexpected_keys"]:
                logger.warning(
                    "This full-model checkpoint contains parameters that "
                    "could not be loaded. This may be acceptable."
                )
                logger.warning("Unexpected keys: %s", resolved["unexpected_keys"])

            # Apply objective state only after every requested checkpoint has
            # passed the validation phase above.
            loss_state_dict = resolved["loss_state_dict"]
            if loss_state_dict is not None:
                loss_fn = self._unwrapped_loss()
                assert loss_fn is not None
                loss_fn.load_state_dict(loss_state_dict, strict=True)

            # Record destination coverage after a successful load. Weight
            # export uses this to reject constructor-initialized leftovers.
            loaded_keys = tuple(sorted(state_dict))
            self.loaded_weight_keys.update(loaded_keys)
            self.loaded_weight_sources.append(
                {
                    "module": module,
                    "model_name": model_name,
                    "path": weight_path,
                    "keys": loaded_keys,
                }
            )

            # Only a top-level model.weight_path request may restore training
            # state. Module-scoped imports are weights-only, even when the
            # module happens to have the same name as the standalone model.
            if not is_full_model and any(
                key in checkpoint
                for key in ("optimizer", "lr_scheduler", "global_step")
            ):
                logger.info(
                    "Ignoring training state in scoped checkpoint for module %s.",
                    module,
                )
            if self.train and is_full_model and self.restore_optimizer:
                if "optimizer" not in checkpoint:
                    strict_resume = getattr(
                        self, "strict_resume", self.restore_optimizer
                    )
                    if strict_resume:
                        raise KeyError(
                            "Cannot resume training: checkpoint has no "
                            "optimizer state."
                        )
                    warnings.warn(
                        "Checkpoint has no optimizer state; automatic resume "
                        "will retain saved progress but restart the optimizer.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                else:
                    self.optimizer.load_state_dict(checkpoint["optimizer"])
                    if self.scaler is not None and "grad_scaler" in checkpoint:
                        self.scaler.load_state_dict(checkpoint["grad_scaler"])

                    lr_scheduler = getattr(self, "lr_scheduler", None)
                    if lr_scheduler is not None:
                        scheduler = checkpoint.get("lr_scheduler")
                        restart_scheduler = (
                            scheduler is None
                            or getattr(self, "scheduler_resume", "restore") == "restart"
                        )
                        if restart_scheduler:
                            self._restore_scheduler_initial_param_groups()
                        if scheduler is None:
                            warnings.warn(
                                "Checkpoint has no learning-rate-scheduler "
                                "state; the configured scheduler will restart.",
                                RuntimeWarning,
                                stacklevel=2,
                            )
                        elif not restart_scheduler:
                            lr_scheduler.load_state_dict(scheduler)

            # Restore progress and provenance from the main checkpoint only.
            if is_full_model:
                load_progress = not self.train or getattr(
                    self, "load_training_progress", True
                )
                if load_progress and "global_step" in checkpoint:
                    self.start_iteration = checkpoint["global_step"] + 1
                    global_epoch = checkpoint.get("global_epoch")
                    self.start_epoch = (
                        None if global_epoch is None else float(global_epoch)
                    )
                    if self.train and self.start_epoch is None:
                        warnings.warn(
                            "Checkpoint has no global epoch; resumed epoch "
                            "progress must be inferred from the current batch "
                            "size.",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                manifest = checkpoint.get("manifest")
                if manifest is not None:
                    self.checkpoint_manifest = deepcopy(manifest)
                config = checkpoint.get("config")
                if config is not None:
                    self.checkpoint_config = deepcopy(config)
                datasets = checkpoint.get("datasets")
                if datasets is not None:
                    self.checkpoint_datasets = deepcopy(datasets)
                if load_progress:
                    validation = checkpoint.get("validation")
                    if validation is not None:
                        self.checkpoint_validation = deepcopy(validation)
                if getattr(
                    self,
                    "resume_training",
                    getattr(self, "restore_optimizer", False),
                ):
                    runtime_state = checkpoint.get("runtime_state")
                    if runtime_state is None:
                        warnings.warn(
                            "Checkpoint has no RNG or loader runtime state; "
                            "continuation will not be bit-for-bit exact.",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                    else:
                        self.checkpoint_runtime_state = deepcopy(runtime_state)

            logger.info("Done.")

    def prepare_data(
        self, data: Mapping[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Fetches the necessary data products to form the input to the forward
        function and the input to the loss function.

        Parameters
        ----------
        data : dict
            Dictionary of input data product keys, each of which maps to its
            associated batched data product

        Returns
        -------
        input_dict : dict
            Input to the forward pass of the model
        loss_dict : dict
            Labels to be used in the loss computation
        """
        # Fetch the requested data products
        input_dict, loss_dict = {}, {}
        with torch.set_grad_enabled(self.train):
            # Load the data products for the model forward
            input_dict = {}
            for param, name in self.input_dict.items():
                if name not in data:
                    raise ValueError(
                        f"Must provide `{name}` in the dataloader schema to "
                        "input into the model forward."
                    )

                value = data[name]
                if isinstance(value, (TensorBatch, ClusterLabelBatch)):
                    value = data[name].to_tensor(device=self.device, dtype=self.dtype)
                input_dict[param] = value

            # Load the data products for the loss function
            loss_dict = {}
            if self.loss_dict is not None:
                for param, name in self.loss_dict.items():
                    if name not in data:
                        raise ValueError(
                            f"Must provide `{name}` in the dataloader schema "
                            "to input into the loss function."
                        )

                    value = data[name]
                    if isinstance(value, (TensorBatch, ClusterLabelBatch)):
                        value = data[name].to_tensor(
                            device=self.device, dtype=self.dtype
                        )
                    loss_dict[param] = value

        return input_dict, loss_dict

    def forward(
        self, data: Mapping[str, Any], iteration: int | None = None
    ) -> dict[str, Any]:
        """Pass one minibatch of data through the network and the loss.

        Load one minibatch of data. pass it through the network forward
        function and the loss computation. Store the output.

        Parameters
        ----------
        data : dict
            Dictionary of input data product keys which each map to its
            associated batched data product
        iteration : int, optional
            Iteration number (relevant for time-dependant losses)

        Returns
        -------
        dict
            Dictionary of model and loss outputs
        """
        # Prepare the input to the forward and loss functions
        input_dict, loss_dict = self.prepare_data(data)

        # If in train mode, record the gradients for backward step
        with (
            torch.set_grad_enabled(self.train),
            precision_scope(self.precision, self.sparse_backend),
        ):
            # Apply the model forward
            result = self.net(**input_dict)

            # Compute the loss if one is specified, append results
            if self.loss_dict:
                # Configured loss inputs guarantee construction of a loss module.
                assert self.loss_fn is not None
                if not self.time_dependent:
                    result.update(self.loss_fn(**loss_dict, **result))
                else:
                    result.update(
                        self.loss_fn(iteration=iteration, **loss_dict, **result)
                    )

        return result

    def backward(
        self, loss: Any, iteration: int | None = None
    ) -> dict[str, float | int]:
        """Run the backward step on the model.

        Parameters
        ----------
        loss : torch.tensor
            Scalar loss value to step the model weights
        iteration : int, optional
            Zero-based optimizer iteration used by gradient-tracking cadence.

        Returns
        -------
        dict
            Gradient diagnostics collected before the optimizer update. Empty
            when tracking is disabled or the iteration is off cadence.
        """
        # Fail with model-level context instead of PyTorch's opaque message
        # when a configured objective is detached from the trainable graph.
        if not isinstance(loss, torch.Tensor) or not loss.requires_grad:
            raise RuntimeError(
                "Cannot run backward because the loss does not require gradients. "
                "Ensure it depends on at least one trainable model parameter."
            )

        # Run the model backward
        with precision_scope(self.precision, self.sparse_backend):
            if self.scaler is None:
                loss.backward()
            else:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)

        # Read synchronized gradients before the optimizer can modify them.
        gradient_metrics: dict[str, float | int] = {}
        tracker = getattr(self, "gradient_tracker", None)
        if tracker is not None:
            if iteration is None:
                raise ValueError(
                    "Gradient tracking requires the current training iteration."
                )
            gradient_metrics = tracker.collect(iteration)

        # Step the optimizer
        if self.scaler is None:
            self.optimizer.step()
        else:
            scale = self.scaler.get_scale()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            # An overflow bypasses both the parameter and scheduler updates.
            if self.scaler.get_scale() < scale:
                logger.warning(
                    "Skipped optimizer update at iteration %s due to FP16 overflow.",
                    iteration,
                )
                return gradient_metrics

        # Per-update schedules advance immediately after the optimizer.
        self.step_scheduler("step")

        # If the model has a buffer that needs to be updated, do it after
        # the trainable parameter update
        if hasattr(self.net, "update_buffers"):
            logger.info("Updating buffers")
            self.net.update_buffers()

        return gradient_metrics

    def cast_to_numpy(self, result: dict[str, Any]) -> None:
        """Casts the model output data products to numpy object in place.

        Parameters
        ----------
        result : dict
            Dictionary of model and loss outputs
        """
        # Loop over the key, value pairs in the result dictionary
        for key, value in result.items():
            if isinstance(value, ClusterLabelBatch):
                result[key] = value.to_numpy()
                continue
            if isinstance(value, TensorBatchConvertible):
                value = value.to_tensor_batch()

            # Cast to numpy or python scalars
            if np.isscalar(value):
                # Scalar
                result[key] = value

            elif isinstance(value, torch.Tensor) and value.numel() == 1:
                # Scalar tensor
                result[key] = value.item()

            elif isinstance(value, (TensorBatch, IndexBatch, EdgeIndexBatch)):
                # Batch of data
                result[key] = value.to_numpy()

            elif (
                isinstance(value, list)
                and len(value) > 0
                and isinstance(value[0], (TensorBatch, TensorBatchConvertible))
            ):
                # List of tensor batches
                result[key] = [
                    (
                        v.to_tensor_batch().to_numpy()
                        if isinstance(v, TensorBatchConvertible)
                        else v.to_numpy()
                    )
                    for v in value
                ]

            else:
                dtype = type(value)
                raise ValueError(f"Cannot cast output {key} of type {dtype} to numpy.")

    def step_scheduler(
        self,
        interval: str,
        metrics: Mapping[str, float] | None = None,
    ) -> None:
        """Advance a learning-rate scheduler at its configured boundary.

        Parameters
        ----------
        interval : str
            Boundary which just completed. Supported values are ``step``,
            ``epoch`` and ``validation``.
        metrics : mapping[str, float], optional
            Validation scalars associated with a validation boundary. Required
            when the scheduler configuration specifies ``monitor``.
        """
        if self.lr_scheduler is None or self.lr_scheduler_interval != interval:
            return

        if self.lr_scheduler_monitor is None:
            self.lr_scheduler.step()
            return
        if metrics is None or self.lr_scheduler_monitor not in metrics:
            available = "" if metrics is None else ", ".join(sorted(metrics))
            raise KeyError(
                "Learning-rate scheduler metric "
                f"`{self.lr_scheduler_monitor}` was not produced. Available "
                f"scalar metrics: {available or 'none'}."
            )
        self.lr_scheduler.step(float(metrics[self.lr_scheduler_monitor]))

    def _restore_scheduler_initial_param_groups(self) -> None:
        """Reapply optimizer values captured from the fresh scheduler setup.

        Optimizer checkpoints include parameter-group hyperparameters such as
        the current learning rate. Reapplying the configured values keeps the
        optimizer's accumulated tensor state while giving a restarted scheduler
        the same initial conditions it had immediately after construction.
        """
        configured_groups = getattr(self, "_scheduler_restart_param_groups", None)
        optimizer_groups = getattr(self.optimizer, "param_groups", None)
        if configured_groups is None or optimizer_groups is None:
            return
        if len(configured_groups) != len(optimizer_groups):
            raise ValueError(
                "Cannot restart the learning-rate scheduler because the "
                "configured and restored optimizer parameter-group counts differ."
            )
        for group, configured in zip(optimizer_groups, configured_groups):
            group.update(deepcopy(configured))

    def save_state(
        self,
        iteration: int,
        epoch: float | None,
        validation: Mapping[str, Any] | None = None,
        *,
        config: Mapping[str, Any] | None = None,
        datasets: Mapping[str, Any] | None = None,
        runtime_state: Mapping[str, Any] | None = None,
        completion: Mapping[str, Any] | None = None,
        world_size: int = 1,
    ) -> str:
        """Save the model state.

        Save the training state associated with this checkpoint:
        - global_step (iteration)
        - global_epoch (epoch progress)
        - state_dict (model parameter values)
        - loss_state_dict (optional trainable objective parameters)
        - optimizer (optimizer parameter values)
        - lr_scheduler (optional scheduler parameter values)
        - runtime_state (per-rank RNG and loader continuation state)
        - completion (optional intentional terminal condition)
        - manifest/config/datasets (artifact provenance)
        - validation (optional metrics and early-stopping progress)

        Parameters
        ----------
        iteration : int
            Iteration step index
        epoch : float, optional
            Epoch progress associated with the checkpoint.
        validation : mapping, optional
            Validation metrics and early-stopping state associated with these
            exact weights.
        config : mapping, optional
            Complete normalized driver configuration.
        datasets : mapping, optional
            Resolved training and validation dataset provenance.
        runtime_state : mapping, optional
            Per-rank RNG and loader continuation state.
        completion : mapping, optional
            Description of an external terminal condition associated with this
            checkpoint, such as an intentional graceful-stop request.
        world_size : int, default 1
            Number of training processes represented by the checkpoint.

        Returns
        -------
        str
            Path to the serialized checkpoint artifact.
        """
        # Make sure that the weight prefix is valid
        if not self.weight_prefix:
            raise ValueError("Must provide a weight prefix to store model state.")

        suffix = "initial" if iteration == -1 else str(iteration)
        filename = f"{self.weight_prefix}-{suffix}.ckpt"
        model = self.net if not self.distributed else self.net.module
        checkpoint = {
            "format_version": CHECKPOINT_FORMAT_VERSION,
            "config": deepcopy(dict(config or {})),
            "datasets": deepcopy(dict(datasets or {})),
            "global_step": iteration,
            "global_epoch": epoch,
            "state_dict": model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }

        if self.sparse_backend != "minkowski":
            checkpoint["sparse_backend"] = self.sparse_backend
        if self.precision is not None:
            checkpoint["precision"] = self.precision
        if self.scaler is not None:
            checkpoint["grad_scaler"] = self.scaler.state_dict()

        # Parameter-free objectives deliberately add no checkpoint field,
        # retaining compatibility with existing sum/fixed checkpoints.
        loss_fn = self._unwrapped_loss()
        if loss_fn is not None:
            loss_state = loss_fn.state_dict()
            if loss_state:
                checkpoint["loss_state_dict"] = loss_state

        scheduler = getattr(self, "lr_scheduler", None)
        if scheduler is not None:
            checkpoint["lr_scheduler"] = scheduler.state_dict()
        if runtime_state is not None:
            checkpoint["runtime_state"] = deepcopy(dict(runtime_state))
        if validation is not None:
            checkpoint["validation"] = dict(validation)
        if completion is not None:
            checkpoint["completion"] = deepcopy(dict(completion))

        checkpoint["manifest"] = CheckpointManifest.create(
            world_size,
            contents=tuple(sorted(checkpoint)),
        ).to_dict()

        save_checkpoint(checkpoint, filename)
        return filename

    def save_best_state(
        self,
        checkpoint_path: str,
        path: str | None = None,
    ) -> str:
        """Promote an existing snapshot to the stable best-checkpoint path.

        Parameters
        ----------
        checkpoint_path : str
            Snapshot produced for the current validation boundary.
        path : str, optional
            Explicit best-checkpoint destination. Defaults to
            ``<weight_prefix>-best.ckpt``.

        Returns
        -------
        str
            Path to the promoted checkpoint artifact.
        """
        best_path = path or f"{self.weight_prefix}-best.ckpt"
        promote_checkpoint(checkpoint_path, best_path)
        return best_path

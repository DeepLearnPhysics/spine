"""Factories for dense activation and normalization layers."""

from __future__ import annotations

import torch

from spine.config.factory import Config, Registry, instantiate, resolve_module_provider

__all__ = ["act_factory", "norm_factory"]


def act_dict() -> Registry:
    """Build the registry of supported dense activation layers.

    Returns
    -------
    Registry
        Mapping from configuration names to activation module classes.
    """

    activations = {
        "none": torch.nn.Identity,
        "elu": torch.nn.ELU,
        "relu": torch.nn.ReLU,
        "lrelu": torch.nn.LeakyReLU,
        "prelu": torch.nn.PReLU,
        "selu": torch.nn.SELU,
        "celu": torch.nn.CELU,
        "tanh": torch.nn.Tanh,
        "sigmoid": torch.nn.Sigmoid,
        "softmax": torch.nn.Softmax,
        "softplus": torch.nn.Softplus,
        "mish": torch.nn.Mish,
    }

    return activations


class _DenseBatchNorm(torch.nn.BatchNorm1d):
    """Use running statistics for a lone feature row during training.

    A graph can have a single node or edge even in a multi-event batch.
    Keep the affine transform differentiable without updating the running
    moments or batch counter from that singleton.
    """

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Normalize dense features, preserving native behavior without buffers."""
        if (
            self.training
            and self.track_running_stats
            and input.ndim == 2
            and input.shape[0] == 1
        ):
            return torch.nn.functional.batch_norm(
                input,
                self.running_mean,
                self.running_var,
                self.weight,
                self.bias,
                training=False,
                eps=self.eps,
            )
        return super().forward(input)


def norm_dict() -> Registry:
    """Build the registry of supported dense normalization layers.

    Returns
    -------
    Registry
        Mapping from configuration names to normalization module classes.
    """

    normalizations = {
        "none": torch.nn.Identity,
        "batch_norm": _DenseBatchNorm,
        "instance_norm": torch.nn.InstanceNorm1d,
        "group_norm": torch.nn.GroupNorm,
        "layer_norm": torch.nn.LayerNorm,
    }

    return normalizations


def act_factory(cfg: Config) -> torch.nn.Module:
    """Instantiates an activation layer.

    Parameters
    ----------
    cfg : str or mapping
        Activation name or configuration containing constructor arguments.

    Returns
    -------
    torch.nn.Module
        Instantiated activation layer.
    """
    return instantiate(act_dict(), cfg)


def norm_factory(cfg: Config, num_features: int | None = None) -> torch.nn.Module:
    """Instantiates a normalization layer.

    Parameters
    ----------
    cfg : str or mapping
        Normalization name or configuration containing constructor arguments.
    num_features : int, optional
        Number of features to normalize.

    Returns
    -------
    torch.nn.Module
        Instantiated normalization layer.
    """
    if num_features is None:
        return instantiate(norm_dict(), cfg)

    provider = resolve_module_provider(cfg, warn_deprecated=False)
    width_key = {
        "layer_norm": "normalized_shape",
        "group_norm": "num_channels",
    }.get(provider, "num_features")
    return instantiate(norm_dict(), cfg, **{width_key: num_features})

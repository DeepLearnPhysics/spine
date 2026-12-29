"""Experimental 3D spconv adapter with Minkowski-compatible parameters."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from math import sqrt
from typing import Any, Union

import torch

try:
    import spconv.constants as constants
    import spconv.pytorch as sp
except ImportError as exc:
    raise ImportError(
        "SPINE_SPARSE_BACKEND=spconv requires spconv and matching cumm."
    ) from exc


# Preserve divisibility through six stride-two reductions, including
# inputs whose lower corner has negative coordinates.
_ALIGNMENT = 2**6
SpatialArg = Union[int, Sequence[int], "torch.Tensor"]


@contextmanager
def tf32_scope(enabled: bool) -> Iterator[None]:
    """Apply spconv's independent TF32 switch for the duration of a model pass.

    Parameters
    ----------
    enabled : bool
        Whether spconv may use TF32 during this pass.
    """
    previous = constants.SPCONV_ALLOW_TF32
    try:
        constants.SPCONV_ALLOW_TF32 = enabled
        yield
    finally:
        constants.SPCONV_ALLOW_TF32 = previous


@dataclass(eq=False)
class _Map:
    """Keep the native indice dictionary alive independently of activations."""

    template: sp.SparseConvTensor
    coords: torch.Tensor
    stride: tuple[int, ...]
    origin: tuple[int, ...]
    parent: _Map | None = None

    def get_tensor_stride(self) -> tuple[int, ...]:
        """Return the lattice spacing in original coordinate units."""
        return self.stride

    def replace(self, values: torch.Tensor) -> _Tensor:
        """Reuse this coordinate map with a new feature matrix."""
        if len(values) != len(self.coords):
            raise ValueError("Feature count does not match the coordinate map.")
        return _Tensor(self.template.replace_feature(values), self)


@dataclass(eq=False)
class _Tensor:
    """Pair native activations with their map and optional input row indices."""

    native: sp.SparseConvTensor
    key: _Map
    unique: torch.Tensor | None = None
    inverse: torch.Tensor | None = None

    @property
    def D(self) -> int:
        """Return the spatial dimension."""
        return len(self.key.stride)

    @property
    def F(self) -> torch.Tensor:
        """Return the active feature rows."""
        return self.native.features

    @property
    def coordinate_manager(self) -> _Map:
        """Return the root map shared by a downsampling chain."""
        return coordinate_manager(self)

    def check(self, other: _Tensor) -> None:
        """Reject implicit unions or reordered sparse rows."""
        if self.key is not other.key and (
            self.key.stride != other.key.stride
            or not torch.equal(self.key.coords, other.key.coords)
        ):
            raise ValueError(
                "Sparse tensors must have matching coordinates and stride."
            )

    def __add__(self, other: _Tensor) -> _Tensor:
        """Add features at matching sites."""
        self.check(other)
        return self.key.replace(features(self) + features(other))

    def __mul__(self, other: _Tensor) -> _Tensor:
        """Multiply features at matching sites."""
        self.check(other)
        return self.key.replace(features(self) * features(other))

    def __truediv__(self, other: _Tensor) -> _Tensor:
        """Divide features at matching sites."""
        self.check(other)
        return self.key.replace(features(self) / features(other))


def _wrap(
    native: sp.SparseConvTensor,
    coords: torch.Tensor,
    stride: tuple[int, ...],
    origin: tuple[int, ...],
    parent: _Map | None = None,
) -> _Tensor:
    """Cache indices without retaining the activation graph."""
    template = native.replace_feature(native.features.new_empty((len(coords), 0)))
    return _Tensor(native, _Map(template, coords, stride, origin, parent))


def _quantize(
    coords: torch.Tensor, values: torch.Tensor, reduction: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Preserve first occurrence order even when torch.unique sorts its result."""
    _, inverse, counts = torch.unique(
        coords, dim=0, return_inverse=True, return_counts=True
    )
    rows = torch.arange(len(coords), device=coords.device)
    if len(counts) == len(coords):
        return coords, values, rows, rows
    first = torch.full_like(counts, len(coords))
    first.scatter_reduce_(0, inverse, rows, "amin")
    first, order = first.sort()
    inverse = order.argsort()[inverse]
    if reduction == "first":
        result = values[first]
    elif reduction in ("sum", "mean"):
        result = values.new_zeros((len(first), values.size(1))).index_add_(
            0, inverse, values
        )
        if reduction == "mean":
            result = result / counts[order, None].to(values.dtype)
    else:
        raise ValueError(f"Unknown duplicate reduction {reduction}")
    return coords[first], result, first, inverse


def create_tensor(
    *,
    features: torch.Tensor,
    coordinates: torch.Tensor | None = None,
    tensor_stride: Sequence[int] | None = None,
    coordinate_map_key: _Map | None = None,
    coordinate_manager: _Map | None = None,
    duplicate_reduction: str = "sum",
) -> _Tensor:
    """Build a native tensor from signed sites or reuse an existing map.

    Parameters
    ----------
    features : torch.Tensor
        Feature rows in input order.
    coordinates : torch.Tensor, optional
        Integer rows containing batch, x, y and z.
    tensor_stride : sequence of int, optional
        Spacing along each spatial axis.
    coordinate_map_key : _Map, optional
        Existing map to reuse when coordinates are omitted.
    coordinate_manager : _Map, optional
        Accepted for compatibility. The key already owns the native indices.
    duplicate_reduction : str, default 'sum'
        Combine repeated sites by sum, mean or first occurrence.

    Returns
    -------
    _Tensor
        Native activations and their coordinate provenance.
    """
    if coordinates is None:
        if coordinate_map_key is None:
            raise ValueError("Provide coordinates or a coordinate map key.")
        return coordinate_map_key.replace(features)
    if coordinates.shape[1] != 4:
        raise NotImplementedError("spconv requires three spatial dimensions.")
    if tensor_stride is None:
        tensor_stride = (1, 1, 1)
    coords, values, first, inverse = _quantize(
        coordinates.to(device=features.device, dtype=torch.int32),
        features,
        duplicate_reduction,
    )
    stride = coords.new_tensor(tensor_stride)
    xyz = coords[:, 1:]
    sites = xyz // stride

    # Encode signed lattice coordinates as nonnegative native indices.
    lo = sites.amin(0) // _ALIGNMENT * _ALIGNMENT
    indices = torch.cat((coords[:, :1], sites - lo), 1).int()
    shape = ((indices[:, 1:].amax(0) // _ALIGNMENT + 1) * _ALIGNMENT).tolist()
    native = sp.SparseConvTensor(values, indices, shape, int(coords[:, 0].max()) + 1)
    result = _wrap(native, coords, tuple(tensor_stride), tuple((lo * stride).tolist()))
    result.unique, result.inverse = first, inverse
    return result


def concatenate(*tensors: _Tensor) -> _Tensor:
    """Join feature columns after checking coordinate alignment.

    Parameters
    ----------
    *tensors : _Tensor
        Sparse inputs with identical coordinates and stride.

    Returns
    -------
    _Tensor
        Combined channels on the first input map.
    """
    for other in tensors[1:]:
        tensors[0].check(other)
    return tensors[0].key.replace(torch.cat([features(t) for t in tensors], 1))


def features(tensor: _Tensor) -> torch.Tensor:
    """Return the active feature rows.

    Parameters
    ----------
    tensor : _Tensor
        Sparse tensor to inspect.

    Returns
    -------
    torch.Tensor
        Feature matrix with one row per active site.
    """
    return tensor.native.features


def coordinates(tensor: _Tensor) -> torch.Tensor:
    """Return signed coordinates in the original lattice.

    Parameters
    ----------
    tensor : _Tensor
        Sparse tensor to inspect.

    Returns
    -------
    torch.Tensor
        Batch and spatial coordinates in feature row order.
    """
    return tensor.key.coords


def tensor_stride(tensor: _Tensor) -> tuple[int, ...]:
    """Return spatial spacing for the current level.

    Parameters
    ----------
    tensor : _Tensor
        Sparse tensor to inspect.

    Returns
    -------
    tuple of int
        Lattice spacing along each spatial axis.
    """
    return tensor.key.stride


def coordinate_map_key(tensor: _Tensor) -> _Map:
    """Return the map for this tensor.

    Parameters
    ----------
    tensor : _Tensor
        Sparse tensor to inspect.

    Returns
    -------
    _Map
        Map used to replace features without rebuilding native indices.
    """
    return tensor.key


def coordinate_manager(tensor: _Tensor) -> _Map:
    """Return the root map shared by a downsampling chain.

    Parameters
    ----------
    tensor : _Tensor
        Sparse tensor to inspect.

    Returns
    -------
    _Map
        Root map of the encoder chain.
    """
    key = tensor.key
    while key.parent is not None:
        key = key.parent
    return key


def unique_index(tensor: _Tensor) -> torch.Tensor | None:
    """Return the first input row for each unique site.

    Parameters
    ----------
    tensor : _Tensor
        Sparse tensor to inspect.

    Returns
    -------
    torch.Tensor or None
        First input row per site, if input provenance is available.
    """
    return tensor.unique


def inverse_mapping(tensor: _Tensor) -> torch.Tensor | None:
    """Return the unique site index for each input row.

    Parameters
    ----------
    tensor : _Tensor
        Sparse tensor to inspect.

    Returns
    -------
    torch.Tensor or None
        Site index per input row, if input provenance is available.
    """
    return tensor.inverse


def features_at_coordinates(tensor: _Tensor, queries: torch.Tensor) -> torch.Tensor:
    """Gather exact lattice sites, including repeated rows and missing queries.

    Parameters
    ----------
    tensor : _Tensor
        Sparse tensor to inspect.
    queries : torch.Tensor
        Rows of batch and integer spatial coordinates in output order.

    Returns
    -------
    torch.Tensor
        One feature row per query, with zeros for absent sites.
    """
    coords = coordinates(tensor)
    if not torch.equal(queries, queries.floor()):
        raise NotImplementedError("spconv does not implement continuous interpolation.")
    _, ids = torch.unique(
        torch.cat((coords, queries.to(coords))), dim=0, return_inverse=True
    )
    values = features(tensor)
    rows = ids.new_full((len(ids),), len(coords))
    rows[ids[: len(coords)]] = torch.arange(len(coords), device=ids.device)
    return torch.nn.functional.pad(values, (0, 0, 0, 1))[rows[ids[len(coords) :]]]


def _scalar(value: SpatialArg) -> int:
    """Normalize an isotropic three-axis argument."""
    if isinstance(value, int):
        return value
    values = torch.as_tensor(value).flatten().tolist()
    if len(values) != 3 or len(set(values)) != 1:
        raise NotImplementedError("spconv currently requires isotropic 3D kernels.")
    return int(values[0])


def _native_weight(kernel: torch.Tensor, size: int) -> torch.Tensor:
    """ME offsets advance x first. spconv stores [out, x, y, z, in]."""
    return (
        kernel.view(size, size, size, *kernel.shape[-2:])
        .permute(4, 2, 1, 0, 3)
        .contiguous()
    )


class _Convolution(torch.nn.Module):
    """Retain ME kernel layout in model state and convert only for dispatch."""

    transpose = False

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: SpatialArg,
        stride: SpatialArg,
        dilation: SpatialArg,
        bias: bool,
        dimension: int,
        kernel_generator: Any,
        expand_coordinates: bool,
        convolution_mode: Any = None,
    ) -> None:
        super().__init__()
        k, s = _scalar(kernel_size), _scalar(stride)
        if (
            dimension != 3
            or kernel_generator is not None
            or expand_coordinates
            or convolution_mode is not None
            or _scalar(dilation) != 1
            or not (
                (k == s == 2) or (s == 1 and k > 0 and k % 2 and not self.transpose)
            )
        ):
            raise NotImplementedError(
                "spconv supports odd 3D submanifold kernels and paired 2x2x2 down/up convolutions."
            )
        self.size, self.stride, self.out_channels = k, s, out_channels
        shape = (in_channels, out_channels)
        self.kernel = torch.nn.Parameter(
            torch.empty(shape if k == 1 else (k**3, *shape))
        )
        self.bias = torch.nn.Parameter(torch.empty(1, out_channels)) if bias else None
        bound = 1 / sqrt(k**3 * (out_channels if self.transpose else in_channels))
        torch.nn.init.uniform_(self.kernel, -bound, bound)
        if bias:
            torch.nn.init.uniform_(self.bias, -bound, bound)
        if k == 1:
            return
        if s == 1:
            self.op = sp.SubMConv3d(
                *shape, k, padding=k // 2, indice_key=f"subm{k}", bias=False
            )
        elif self.transpose:
            self.op = sp.SparseInverseConv3d(*shape, k, indice_key="down", bias=False)
        else:
            self.op = sp.SparseConv3d(
                *shape, k, stride=s, indice_key="down", bias=False
            )

        # Only the canonical parameter participates in serialization and Adam.
        self.op.register_parameter("weight", None)

    def _input(self, tensor: _Tensor) -> sp.SparseConvTensor:
        """Validate lattice alignment and isolate each inverse pair's index cache."""
        key = tensor.key
        if key.parent is None and key.stride != (1, 1, 1):
            if torch.any(key.coords[:, 1:] % key.coords.new_tensor(key.stride)):
                raise ValueError(
                    "Convolution requires coordinates on the stride lattice."
                )
        native = tensor.native
        if self.transpose and key.parent is None:
            raise NotImplementedError(
                "spconv inverse convolution needs a paired downsampling map."
            )
        if self.stride == 2 and not self.transpose:
            if any(n % 2 for n in native.spatial_shape) or any(
                o % (2 * s) for o, s in zip(key.origin, key.stride)
            ):
                raise NotImplementedError(
                    "Exceeded the supported spconv downsampling depth."
                )

            # Each level owns its own inverse pair. Keep the parent for the decoder.
            native = sp.SparseConvTensor(
                native.features,
                native.indices,
                native.spatial_shape,
                native.batch_size,
            )
        return native

    def _output_map(self, key: _Map, output: sp.SparseConvTensor) -> _Map:
        """Recover the parent on upsampling or construct a child on downsampling."""
        if self.stride == 1:
            key.template.indice_dict.update(output.indice_dict)
        elif self.transpose:
            assert key.parent is not None
            key = key.parent
        elif self.stride == 2:
            stride = tuple(2 * s for s in key.stride)
            coords = output.indices.clone()
            coords[:, 1:] = coords[:, 1:] * coords.new_tensor(
                stride
            ) + coords.new_tensor(key.origin)
            key = _wrap(output, coords, stride, key.origin, key).key
        return key

    def forward(self, tensor: _Tensor) -> _Tensor:
        key = tensor.key
        if tensor.D != 3:
            raise ValueError("spconv 3D convolution expects three spatial dimensions.")

        # Match the activation dtype without replacing the optimizer parameter.
        kernel = self.kernel.to(dtype=tensor.F.dtype)
        if self.size == 1:
            values = tensor.F @ kernel
        else:
            native = self._input(tensor)
            weight = _native_weight(kernel, self.size)
            output = torch.func.functional_call(self.op, {"weight": weight}, (native,))
            values = output.features
            key = self._output_map(key, output)
        if self.bias is not None:
            values = values + self.bias.to(dtype=values.dtype)
        return key.replace(values)


class _Inverse(_Convolution):
    """Recover sites from a paired encoder convolution."""

    transpose = True


class _Network(torch.nn.Module):
    """Store the spatial dimension expected by the frontend."""

    def __init__(self, dimension: int) -> None:
        super().__init__()
        self.D = dimension


def _feature_layer(
    layer: type[torch.nn.Module], name: str = "module"
) -> type[torch.nn.Module]:
    """Wrap a dense feature operation with its historical state key."""

    class FeatureLayer(torch.nn.Module):
        """Apply a dense module to active rows."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__()
            setattr(self, name, layer(*args, **kwargs))

        def forward(self, tensor: _Tensor) -> _Tensor:
            operation = getattr(self, name)
            values = features(tensor)

            # Residual projections receive the same half features as convolutions.
            if (
                isinstance(operation, torch.nn.Linear)
                and values.dtype != operation.weight.dtype
            ):
                bias = operation.bias
                output = torch.nn.functional.linear(
                    values,
                    operation.weight.to(values.dtype),
                    None if bias is None else bias.to(values.dtype),
                )
            else:
                output = operation(values)
            return tensor.key.replace(output)

    return FeatureLayer


class _GlobalPool(torch.nn.Module):
    """Reduce active rows independently for each occupied batch."""

    reduction = "mean"

    def forward(self, tensor: _Tensor) -> _Tensor:
        coords = coordinates(tensor)
        batches, rows = torch.unique(coords[:, 0], sorted=True, return_inverse=True)
        values = features(tensor)
        pooled = values.new_zeros((len(batches), values.shape[1]))
        if self.reduction == "sum":
            pooled.index_add_(0, rows, values)
        else:
            pooled.index_reduce_(0, rows, values, self.reduction, include_self=False)
        sites = coords.new_zeros((len(batches), coords.shape[1]))
        sites[:, 0] = batches
        return create_tensor(
            features=pooled, coordinates=sites, tensor_stride=(1,) * tensor.D
        )


class _GlobalSum(_GlobalPool):
    """Sum features per batch."""

    reduction = "sum"


class _GlobalMax(_GlobalPool):
    """Take per-channel maxima per batch."""

    reduction = "amax"


class _Broadcast(torch.nn.Module):
    """Gather pooled rows back onto the original map."""

    multiply = False

    def forward(self, tensor: _Tensor, pooled: _Tensor) -> _Tensor:
        queries = torch.zeros_like(coordinates(tensor))
        queries[:, 0] = coordinates(tensor)[:, 0]
        values = features_at_coordinates(pooled, queries)
        return tensor.key.replace(
            values * features(tensor) if self.multiply else values
        )


class _Multiply(_Broadcast):
    """Multiply each site by its batch features."""

    multiply = True


class _Pruning(torch.nn.Module):
    """Build a fresh map after removing masked sites."""

    def forward(self, tensor: _Tensor, mask: torch.Tensor) -> _Tensor:
        native = tensor.native
        selected = sp.SparseConvTensor(
            features(tensor)[mask],
            native.indices[mask],
            native.spatial_shape,
            native.batch_size,
        )
        return _wrap(
            selected, coordinates(tensor)[mask], tensor.key.stride, tensor.key.origin
        )


class _MaxPool(torch.nn.Module):
    """Reduce disjoint windows on the signed lattice."""

    def __init__(
        self,
        kernel_size: SpatialArg,
        *,
        stride: SpatialArg,
        dilation: SpatialArg,
        kernel_generator: Any,
        dimension: int,
    ) -> None:
        super().__init__()
        self.stride = _scalar(stride)
        if (
            dimension != 3
            or kernel_generator is not None
            or _scalar(dilation) != 1
            or self.stride != _scalar(kernel_size)
            or self.stride < 1
        ):
            raise NotImplementedError(
                "spconv max pooling requires disjoint 3D windows."
            )

    def forward(self, tensor: _Tensor) -> _Tensor:
        stride = tuple(s * self.stride for s in tensor.key.stride)
        sites = coordinates(tensor).clone()
        step = sites.new_tensor(stride)
        sites[:, 1:] = sites[:, 1:] // step * step
        coords, rows = torch.unique(sites, dim=0, return_inverse=True)
        values = features(tensor)
        pooled = values.new_zeros((len(coords), values.shape[1]))
        pooled.index_reduce_(0, rows, values, "amax", include_self=False)
        return create_tensor(features=pooled, coordinates=coords, tensor_stride=stride)


_MODULES = {
    "GlobalPooling": _GlobalPool,
    "GlobalAvgPooling": _GlobalPool,
    "GlobalSumPooling": _GlobalSum,
    "GlobalMaxPooling": _GlobalMax,
    "Pruning": _Pruning,
    "MaxPooling": _MaxPool,
    "Broadcast": _Broadcast,
    "BroadcastMultiplication": _Multiply,
    "Network": _Network,
    "Convolution": _Convolution,
    "ConvolutionTranspose": _Inverse,
    "Linear": _feature_layer(torch.nn.Linear, "linear"),
    "BatchNorm": _feature_layer(torch.nn.BatchNorm1d, "bn"),
}


def module(operation: str) -> type[torch.nn.Module]:
    """Resolve a frontend operation to its sparse implementation.

    Parameters
    ----------
    operation : str
        Backend-neutral layer name requested by the sparse frontend.

    Returns
    -------
    type
        Layer class for the requested operation.
    """
    if operation in _MODULES:
        return _MODULES[operation]
    if operation in {
        "ReLU",
        "PReLU",
        "SELU",
        "CELU",
        "LeakyReLU",
        "ELU",
        "Tanh",
        "Sigmoid",
        "Softplus",
        "Dropout",
    }:
        return _feature_layer(getattr(torch.nn, operation))

    if operation not in {
        "ChannelwiseConvolution",
        "InstanceNorm",
        "AvgPooling",
        "SumPooling",
        "PoolingTranspose",
    }:
        raise ValueError(f"Unknown sparse operation {operation!r}.")

    # The frontend resolves all classes on import. Fail only when requested.
    class Unsupported(torch.nn.Module):
        """Defer unsupported operations until model construction."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise NotImplementedError(f"spconv does not yet support {operation}.")

    return Unsupported

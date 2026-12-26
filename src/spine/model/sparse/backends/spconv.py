"""Experimental 3D spconv adapter with Minkowski-compatible parameters."""

from dataclasses import dataclass
from math import sqrt

import torch
from torch import nn

try:
    import spconv.pytorch as sp
except ImportError as exc:
    raise ImportError(
        "SPINE_SPARSE_BACKEND=spconv requires spconv and matching cumm."
    ) from exc


@dataclass(eq=False)
class _Map:
    """Keep the native indice dictionary alive independently of activations."""

    template: sp.SparseConvTensor
    coords: torch.Tensor
    stride: tuple
    origin: tuple
    parent: "_Map | None" = None

    def get_tensor_stride(self):
        return self.stride

    def replace(self, values):
        if len(values) != len(self.coords):
            raise ValueError("Feature count does not match the coordinate map.")
        return _Tensor(self.template.replace_feature(values), self)


@dataclass(eq=False)
class _Tensor:
    native: sp.SparseConvTensor
    key: _Map
    unique: torch.Tensor | None = None
    inverse: torch.Tensor | None = None

    @property
    def D(self):
        return len(self.key.stride)

    @property
    def F(self):
        return self.native.features

    @property
    def coordinate_manager(self):
        return coordinate_manager(self)

    def check(self, other):
        if self.key is not other.key and (
            self.key.stride != other.key.stride
            or not torch.equal(self.key.coords, other.key.coords)
        ):
            raise ValueError(
                "Sparse tensors must have matching coordinates and stride."
            )

    def __add__(self, other):
        self.check(other)
        return self.key.replace(features(self) + features(other))

    def __mul__(self, other):
        self.check(other)
        return self.key.replace(features(self) * features(other))

    def __truediv__(self, other):
        self.check(other)
        return self.key.replace(features(self) / features(other))


def _wrap(native, coords, stride, origin, parent=None):
    template = native.replace_feature(native.features.new_empty((len(coords), 0)))
    return _Tensor(native, _Map(template, coords, stride, origin, parent))


def _quantize(coords, values, reduction):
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
    features,
    coordinates=None,
    tensor_stride=None,
    coordinate_map_key=None,
    coordinate_manager=None,
    duplicate_reduction="sum",
):
    if coordinates is None:
        return coordinate_map_key.replace(features)
    coords, values, first, inverse = _quantize(
        coordinates.to(device=features.device, dtype=torch.int32),
        features,
        duplicate_reduction,
    )
    stride = coords.new_tensor(tensor_stride)
    xyz = coords[:, 1:]
    sites = xyz // stride
    # Align translation and pad odd boundaries for up to six stride-two reductions.
    lo = sites.amin(0) // 64 * 64
    indices = torch.cat((coords[:, :1], sites - lo), 1).int()
    shape = ((indices[:, 1:].amax(0) // 64 + 1) * 64).tolist()
    native = sp.SparseConvTensor(values, indices, shape, int(coords[:, 0].max()) + 1)
    result = _wrap(native, coords, tuple(tensor_stride), tuple((lo * stride).tolist()))
    result.unique, result.inverse = first, inverse
    return result


def concatenate(*tensors):
    for other in tensors[1:]:
        tensors[0].check(other)
    return tensors[0].key.replace(torch.cat([features(t) for t in tensors], 1))


def features(tensor):
    return tensor.native.features


def coordinates(tensor):
    return tensor.key.coords


def tensor_stride(tensor):
    return tensor.key.stride


def coordinate_map_key(tensor):
    return tensor.key


def coordinate_manager(tensor):
    key = tensor.key
    while key.parent is not None:
        key = key.parent
    return key


def unique_index(tensor):
    return tensor.unique


def inverse_mapping(tensor):
    return tensor.inverse


def features_at_coordinates(tensor, queries):
    """Gather exact lattice sites, including repeated rows and missing queries."""
    coords = coordinates(tensor)
    if not torch.equal(queries, queries.floor()):
        raise NotImplementedError("spconv does not implement continuous interpolation.")
    _, ids = torch.unique(
        torch.cat((coords, queries.to(coords))), dim=0, return_inverse=True
    )
    values = features(tensor)
    rows = ids.new_full((len(ids),), len(coords))
    rows[ids[: len(coords)]] = torch.arange(len(coords), device=ids.device)
    return nn.functional.pad(values, (0, 0, 0, 1))[rows[ids[len(coords) :]]]


def _scalar(value):
    if isinstance(value, int):
        return value
    values = torch.as_tensor(value).flatten().tolist()
    if len(values) != 3 or len(set(values)) != 1:
        raise NotImplementedError("spconv currently requires isotropic 3D kernels.")
    return int(values[0])


def _native_weight(kernel, size):
    """ME offsets advance x first. spconv stores [out, x, y, z, in]."""
    return (
        kernel.view(size, size, size, *kernel.shape[-2:])
        .permute(4, 2, 1, 0, 3)
        .contiguous()
    )


class _Convolution(nn.Module):
    sparse_backend = "spconv"
    transpose = False

    def __init__(
        self,
        in_channels,
        out_channels,
        *,
        kernel_size,
        stride,
        dilation,
        bias,
        dimension,
        kernel_generator,
        expand_coordinates,
        convolution_mode=None,
    ):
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
        self.kernel = nn.Parameter(torch.empty(shape if k == 1 else (k**3, *shape)))
        self.bias = nn.Parameter(torch.empty(1, out_channels)) if bias else None
        bound = 1 / sqrt(k**3 * (out_channels if self.transpose else in_channels))
        nn.init.uniform_(self.kernel, -bound, bound)
        if bias:
            nn.init.uniform_(self.bias, -bound, bound)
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

    def forward(self, tensor):
        key = tensor.key
        if tensor.D != 3:
            raise ValueError("spconv 3D convolution expects three spatial dimensions.")
        if self.size == 1:
            values = features(tensor) @ self.kernel
        else:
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
            weight = _native_weight(self.kernel, self.size)
            output = torch.func.functional_call(self.op, {"weight": weight}, (native,))
            values = output.features
            if self.stride == 1:
                key.template.indice_dict.update(output.indice_dict)
            elif self.transpose:
                key = key.parent
            elif self.stride == 2:
                stride = tuple(2 * s for s in key.stride)
                coords = output.indices.clone()
                coords[:, 1:] = coords[:, 1:] * coords.new_tensor(
                    stride
                ) + coords.new_tensor(key.origin)
                key = _wrap(output, coords, stride, key.origin, key).key
        if self.bias is not None:
            values = values + self.bias
        return key.replace(values)


class _Inverse(_Convolution):
    transpose = True


class _Network(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.D = dimension


def _feature_layer(layer, name="module"):
    class FeatureLayer(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()
            setattr(self, name, layer(*args, **kwargs))

        def forward(self, tensor):
            return tensor.key.replace(getattr(self, name)(features(tensor)))

    return FeatureLayer


class _GlobalPool(nn.Module):
    reduction = "mean"

    def forward(self, tensor):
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
    reduction = "sum"


class _GlobalMax(_GlobalPool):
    reduction = "amax"


class _Broadcast(nn.Module):
    multiply = False

    def forward(self, tensor, pooled):
        queries = torch.zeros_like(coordinates(tensor))
        queries[:, 0] = coordinates(tensor)[:, 0]
        values = features_at_coordinates(pooled, queries)
        return tensor.key.replace(
            values * features(tensor) if self.multiply else values
        )


class _Multiply(_Broadcast):
    multiply = True


class _Pruning(nn.Module):
    def forward(self, tensor, mask):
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


class _MaxPool(nn.Module):
    def __init__(self, kernel_size, *, stride, dilation, kernel_generator, dimension):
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

    def forward(self, tensor):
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
    "Linear": _feature_layer(nn.Linear, "linear"),
    "BatchNorm": _feature_layer(nn.BatchNorm1d, "bn"),
}


def module(operation):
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
        return _feature_layer(getattr(nn, operation))

    class Unsupported(nn.Module):
        def __init__(self, *args, **kwargs):
            raise NotImplementedError(f"spconv does not yet support {operation}.")

    return Unsupported

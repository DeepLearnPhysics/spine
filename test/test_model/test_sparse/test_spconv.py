"""Exercise both real backends in separate processes, including strict reloads."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch


def _production_probe(path, device):
    """Check both decoders and all historical parameter/buffer names."""
    from spine.data import TensorBatch
    from spine.model.uresnet.ppn import UResNetPPN

    config = dict(
        num_classes=3,
        reps=1,
        depth=3,
        filters=4,
        num_input=1,
        activation="relu",
        norm_layer="batch_norm",
    )
    model = UResNetPPN(config, {}).to(device).eval()
    if path.exists():
        model.load_state_dict(
            torch.load(path, map_location=device, weights_only=True), strict=True
        )
    torch.save(model.state_dict(), path)
    rows = torch.tensor(
        [
            [0, -3, 5, 1, 2],
            [0, 0, 0, 0, 3],
            [0, -3, 5, 1, 1],
            [1, 2, 1, 4, 5],
            [1, 1, 3, 5, 6],
        ],
        dtype=torch.float32,
        device=device,
    )
    with torch.no_grad():
        output = model(TensorBatch(rows, counts=torch.tensor([3, 2])))
    result = {name: output[name].tensor for name in ("segmentation", "ppn_points")}

    # Compare every coarse prediction by site, allowing native within-event order.
    for i, (coords, scores, masks) in enumerate(
        zip(output["ppn_coords"], output["ppn_layers"], output["ppn_masks"])
    ):
        assert torch.equal(coords.data, coords.batch_coordinates)
        order = sorted(
            range(len(coords.data)), key=coords.data.cpu().tolist().__getitem__
        )
        result[f"sites_{i}"] = coords.data[order]
        result[f"logits_{i}"] = scores.data[order]
        result[f"masks_{i}"] = masks.data[order]
    return result


def _probe(path, device, training):
    from spine.model import sparse

    torch.manual_seed(19)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = torch.nn.Sequential(
        sparse.Convolution(2, 3, 3, dimension=3, bias=True),
        sparse.Convolution(3, 5, 2, stride=2, dimension=3),
        sparse.ConvolutionTranspose(5, 3, 2, stride=2, dimension=3, bias=True),
        sparse.Convolution(3, 4, 1, dimension=3),
    ).to(device)
    if path.exists():
        model.load_state_dict(
            torch.load(path, map_location=device, weights_only=True), strict=True
        )
    torch.save(model.state_dict(), path)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # Include every offset, a disconnected site, negative coordinates and a batch gap.
    coords = torch.cartesian_prod(torch.tensor([0, 2]), *[torch.arange(-1, 2)] * 3)
    coords = torch.cat((coords, torch.tensor([[2, 5, 7, 9]]))).int()
    coords = coords[
        torch.randperm(len(coords), generator=torch.Generator().manual_seed(7))
    ].to(device)
    x = (
        torch.linspace(-1, 2, len(coords) * 2, device=device)
        .reshape(-1, 2)
        .requires_grad_()
    )
    t = sparse.SparseTensor(x, coords, batch_size=3)
    result = {}
    for i, layer in enumerate(model):
        t = layer(t)
        order = sorted(range(len(t)), key=t.C.cpu().tolist().__getitem__)
        result[f"coords{i}"] = t.C[order]
        result[f"features{i}"] = t.F[order]
        result[f"stride{i}"] = t.tensor_stride
    assert torch.equal(t.C, coords)
    result.update(_production_probe(path.with_name("ppn.pt"), device))
    if not training:
        torch.save(result, path.with_suffix(".result"))
        return
    t.F.square().mean().backward()
    result["input_grad"] = x.grad
    result["grads"] = {k: v.grad for k, v in model.named_parameters()}
    optimizer.step()
    result["updated"] = model.state_dict()
    torch.save(result, path.with_suffix(".result"))


@pytest.mark.skipif(
    importlib.util.find_spec("spconv") is None, reason="optional spconv"
)
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires CUDA"
            ),
        ),
    ],
)
def test_spconv_round_trip(tmp_path, device):
    """Compare coordinates, weights, per-layer values, gradients and Adam."""
    if device == "cpu":
        from spconv.cppconstants import CPU_ONLY_BUILD

        if not CPU_ONLY_BUILD:
            pytest.skip("CPU forward probe requires the CPU-only spconv wheel")
    path = tmp_path / "weights.pt"

    def run(backend, target):
        subprocess.run(
            [sys.executable, __file__, str(path), target, device],
            check=True,
            env=dict(os.environ, SPINE_SPARSE_BACKEND=backend),
        )
        return torch.load(
            path.with_suffix(".result"), map_location="cpu", weights_only=True
        )

    reference = run("minkowski", "cpu")
    original = torch.load(path, weights_only=True)
    actual = run("spconv", device)
    torch.testing.assert_close(
        torch.load(path, map_location="cpu", weights_only=True),
        original,
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(actual, reference, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(run("minkowski", "cpu"), reference, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("size", [2, 3])
def test_spconv_kernel_offsets(size):
    """Check all offsets and their gradients without launching a CUDA kernel."""
    pytest.importorskip("spconv")
    from spine.model.sparse.backends.spconv import _native_weight

    kernel = torch.arange(size**3 * 6, dtype=torch.float32).reshape(-1, 2, 3)
    kernel.requires_grad_()
    native = _native_weight(kernel, size)
    assert native.is_contiguous()
    for i in range(size**3):
        x, y, z = i % size, (i // size) % size, i // (size * size)
        assert torch.equal(native[:, x, y, z, :], kernel[i].T)
    native.square().sum().backward()
    assert torch.equal(kernel.grad, 2 * kernel)


if __name__ == "__main__":
    _probe(Path(sys.argv[1]), sys.argv[2], sys.argv[3] == "cuda")


def test_mixed_projection():
    """FP16 residual projections must update FP32 parameters."""
    pytest.importorskip("spconv")
    from spine.model.sparse.backends import spconv

    layer = spconv.module("Linear")(2, 3)
    x = spconv.create_tensor(
        features=torch.ones(2, 2, dtype=torch.float16),
        coordinates=torch.tensor([[0, 0, 0, 0], [0, 1, 1, 1]]),
    )
    result = layer(x)
    assert result.F.dtype == torch.float16
    result.F.sum().backward()
    for param in layer.parameters():
        assert param.dtype == torch.float32
        torch.testing.assert_close(param.grad, torch.full_like(param, 2))


def test_spconv_site_lookup():
    """Preserve duplicate mappings, signed coordinates and missing rows."""
    pytest.importorskip("spconv")
    from spine.model.sparse.backends import spconv

    sites = torch.tensor([[2, 1, 2, 3], [0, -3, 1, 0], [2, 1, 2, 3]])
    x = spconv.create_tensor(
        features=torch.tensor([[1.0], [2.0], [5.0]]), coordinates=sites
    )
    assert x.inverse.tolist() == [0, 1, 0]
    queries = torch.cat([sites, torch.zeros(1, 4, dtype=torch.long)])
    assert spconv.features_at_coordinates(x, queries).flatten().tolist() == [6, 2, 6, 0]
    pooled = spconv.module("GlobalSumPooling")()(x)
    torch.testing.assert_close(spconv.module("Broadcast")()(x, pooled).F, x.F)
    with pytest.raises(NotImplementedError):
        spconv.module("InstanceNorm")(1)

"""Tests for sparse backend selection and isolation."""

import ast
import importlib.util
import sys
from pathlib import Path

import pytest
import torch

from spine.model import sparse
from spine.model.sparse import backend


def test_sparse_api_does_not_expose_backend_names():
    """Models consume semantic operations, not native backend class names."""
    assert not any(name.startswith("Minkowski") for name in dir(sparse))


@pytest.mark.parametrize(
    "engine,adapter_name", [("MinkowskiEngine", "minkowski"), ("spconv", "spconv")]
)
def test_backend_import_is_isolated_to_adapter(engine, adapter_name):
    """The selected engine may only be imported by its backend adapter."""
    repository = Path(__file__).resolve().parents[3]
    model_root = repository / "src" / "spine" / "model"
    adapter = model_root / "sparse" / "backends" / f"{adapter_name}.py"

    for path in model_root.rglob("*.py"):
        if path == adapter:
            continue
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = {alias.name for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                names = {node.module or ""}
            else:
                continue
            assert engine not in {name.split(".")[0] for name in names}, path


def test_default_backend_implements_public_operations():
    """The default adapter resolves the semantic operation contract."""
    assert backend.name() == "minkowski"
    assert backend.adapter().__name__.endswith(".backends.minkowski")
    assert backend.module("Convolution") is not None


def test_backend_rejects_an_unknown_adapter(monkeypatch):
    """An unsupported configured backend produces a useful public error."""
    monkeypatch.setattr(backend, "_BACKEND_NAME", "does_not_exist")
    monkeypatch.setattr(backend, "_ADAPTER", None)

    with pytest.raises(ValueError, match="Unsupported sparse backend"):
        backend.adapter()


def test_backend_preserves_nested_import_errors(monkeypatch):
    """A backend's missing dependency is not misreported as a bad backend."""

    def fail_import(_):
        raise ModuleNotFoundError("missing dependency", name="dependency")

    monkeypatch.setattr(backend, "_BACKEND_NAME", "broken")
    monkeypatch.setattr(backend, "_ADAPTER", None)
    monkeypatch.setattr(backend.importlib, "import_module", fail_import)

    with pytest.raises(ModuleNotFoundError, match="missing dependency"):
        backend.adapter()


def test_minkowski_adapter_rejects_an_unknown_operation():
    """The selected adapter reports unsupported semantic operations."""
    with pytest.raises(ValueError, match="does not implement"):
        backend.adapter().module("UnknownOperation")


def test_minkowski_adapter_rejects_an_unknown_reduction():
    """The backend validates semantic duplicate-reduction names."""
    with pytest.raises(ValueError, match="Unknown duplicate reduction"):
        backend.adapter().create_tensor(
            features=torch.tensor([[1.0]]),
            coordinates=torch.tensor([[0, 0]], dtype=torch.int32),
            duplicate_reduction="maximum",
        )


@pytest.mark.parametrize(
    "adapter, dependency, message",
    [
        ("minkowski", "MinkowskiEngine", "MinkowskiEngine is required"),
        ("spconv", "spconv.constants", "requires spconv and matching cumm"),
    ],
)
def test_adapter_reports_a_missing_engine(monkeypatch, adapter, dependency, message):
    """Report a missing engine even if another test already imported it."""
    adapter_path = (
        Path(__file__).resolve().parents[3]
        / "src"
        / "spine"
        / "model"
        / "sparse"
        / "backends"
        / f"{adapter}.py"
    )
    spec = importlib.util.spec_from_file_location(
        f"_missing_{adapter}",
        adapter_path,
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, dependency, None)

    with pytest.raises(ImportError, match=message):
        spec.loader.exec_module(module)

"""Tests for geometry parser helpers."""

from __future__ import annotations

import importlib.util
from pathlib import Path


def load_script(path):
    """Import a bin script as a test module."""
    script_path = Path(__file__).resolve().parents[2] / path
    spec = importlib.util.spec_from_file_location(script_path.stem, script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_larsoft_extract_version_handles_nonterminal_version_token():
    module = load_script(Path("bin/geo/parse_larsoft_geometry.py"))
    dune_tag = "dunevd10kt_3view_30deg_v3_refactored_1x8x6ref"

    assert module.extract_version("sbndv2") == 2
    assert module.extract_version(dune_tag) == 3


def test_flow_extract_version_keeps_existing_decimal_tag_behavior():
    module = load_script(Path("bin/geo/parse_flow_geometry.py"))
    dune_tag = "dunevd10kt_3view_30deg_v3_refactored_1x8x6ref"

    assert module.extract_version("mr6-5") == 6.5
    assert module.extract_version(dune_tag) == 3
    assert module.extract_version("untagged", fallback=7) == 7


def test_flow_h5_default_output_does_not_overwrite_input(tmp_path, monkeypatch):
    import h5py

    module = load_script(Path("bin/geo/parse_flow_geometry.py"))
    source = tmp_path / "geometry.h5"
    with h5py.File(source, "w") as stream:
        info = stream.create_group("geometry_info")
        info.attrs["class_version"] = 1
        info.attrs["crs_geometry_file"] = "ndlar_flow.yaml"
    before = source.read_bytes()
    monkeypatch.setattr(
        module,
        "extract_tpc_geometry",
        lambda _: {"dimensions": [], "module_ids": [], "positions": []},
    )
    monkeypatch.setattr(module, "extract_optical_geometry", lambda *_: None)
    module.main(str(source), "v1")
    assert source.read_bytes() == before
    assert (tmp_path / "geometry_geometry.yaml").exists()


def test_larsoft_default_output_preserves_alternative_input_extension(
    tmp_path, monkeypatch
):
    module = load_script(Path("bin/geo/parse_larsoft_geometry.py"))
    source = tmp_path / "icarus-geometry.log"
    source.write_text("geometry\nDetector icarusv2\n")
    monkeypatch.setattr(module, "build_tpc_yaml", lambda *_: {})
    monkeypatch.setattr(module, "build_optical_yaml", lambda *_: None)
    monkeypatch.setattr(module, "build_crt_yaml", lambda *_: None)
    module.main(str(source))
    assert source.read_text() == "geometry\nDetector icarusv2\n"
    assert source.with_name("icarus-geometry_tpc.yaml").exists()

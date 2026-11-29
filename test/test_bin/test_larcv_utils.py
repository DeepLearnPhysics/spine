"""Tests for shared LArCV script helpers."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


def load_larcv_utils():
    """Import ``bin/larcv/utils.py`` as a test module."""
    script_path = Path(__file__).resolve().parents[2] / "bin" / "larcv" / "utils.py"
    spec = importlib.util.spec_from_file_location("larcv_utils", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeKey:
    def __init__(self, name):
        self.name = name

    def GetName(self):
        return self.name


class FakeFile:
    def __init__(self):
        self.keys = [
            FakeKey("metadata"),
            FakeKey("sparse3d_reco_tree"),
        ]
        self.sparse3d_reco_tree = object()

    def GetListOfKeys(self):
        return self.keys

    def Get(self, name):
        return object()


def test_resolve_sources_accepts_direct_paths_and_text_lists(tmp_path):
    """Input paths should resolve consistently from either CLI representation."""
    module = load_larcv_utils()

    assert module.resolve_sources(("a.root", "b.root"), None) == [
        "a.root",
        "b.root",
    ]

    source_list = tmp_path / "files.txt"
    source_list.write_text("c.root\nd.root\n", encoding="utf-8")
    assert module.resolve_sources(None, str(source_list)) == [
        "c.root",
        "d.root",
    ]


def test_resolve_sources_rejects_missing_input():
    """Direct Python calls should receive the same guard as the CLI."""
    module = load_larcv_utils()

    with pytest.raises(ValueError, match="source"):
        module.resolve_sources(None, None)


def test_tree_lookup_uses_larcv_tree_names_and_typed_attributes():
    module = load_larcv_utils()
    root_file = FakeFile()

    assert module.list_tree_keys(root_file) == ["sparse3d_reco_tree"]
    assert module.get_tree_key(root_file) == "sparse3d_reco_tree"
    assert module.get_tree_key(root_file, "cluster3d_pcluster") == (
        "cluster3d_pcluster_tree"
    )
    assert module.get_branch_key("sparse3d_reco_tree") == "sparse3d_reco_branch"
    assert root_file.Get("sparse3d_reco_tree") is not root_file.sparse3d_reco_tree
    assert (
        module.get_tree(root_file, "sparse3d_reco_tree") is root_file.sparse3d_reco_tree
    )


def test_source_list_ignores_blank_lines_and_rejects_empty_lists(tmp_path):
    module = load_larcv_utils()
    path = tmp_path / "files.txt"
    path.write_text("\n a.root \n\nb.root\n")
    assert module.resolve_sources(None, str(path)) == ["a.root", "b.root"]
    path.write_text("\n \n")
    with pytest.raises(ValueError, match="empty"):
        module.resolve_sources(None, str(path))


def test_tree_helpers_handle_missing_trees_and_embedded_tree_word():
    module = load_larcv_utils()
    assert (
        module.get_branch_key("particle_tree_maker_tree")
        == "particle_tree_maker_branch"
    )
    root = FakeFile()
    root.keys = []
    with pytest.raises(ValueError, match="No LArCV trees"):
        module.get_tree_key(root)

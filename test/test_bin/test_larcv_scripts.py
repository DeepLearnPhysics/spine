"""Behavioral regressions for standalone LArCV utilities without ROOT."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from .test_larcv_utils import load_larcv_utils


def load_script(monkeypatch, name):
    monkeypatch.setitem(sys.modules, "larcv", SimpleNamespace(larcv=SimpleNamespace()))
    monkeypatch.setitem(sys.modules, "ROOT", SimpleNamespace(TFile=None))
    monkeypatch.setitem(sys.modules, "utils", load_larcv_utils())
    path = Path(__file__).resolve().parents[2] / "bin" / "larcv" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("failure", [None, "read", "save", "finalize"])
def test_offset_loads_producer_not_entry_and_preserves_original_on_failure(
    monkeypatch, tmp_path, capsys, failure
):
    module = load_script(monkeypatch, "larcv_inject_run_number")
    original = tmp_path / "input.root"
    temporary = tmp_path / "input_tmp.root"
    original.write_text("original")
    temporary.write_text("updated")
    saved = []

    class Manager:
        def get_n_entries(self):
            return 40  # More events than the number of producers.

        def read_entry(self, entry):
            self.entry, self.loaded = entry, False
            return not (failure == "read" and entry == 32)

        def get_data(self, producer):
            assert producer == 0
            self.loaded = True

        def event_id(self):
            assert self.loaded
            return SimpleNamespace(
                run=lambda: 100 + self.entry, subrun=lambda: 2, event=lambda: self.entry
            )

        def set_id(self, *ids):
            self.ids = ids

        def save_entry(self):
            saved.append(self.ids)
            return not (failure == "save" and self.entry == 32)

        def finalize(self):
            if failure == "finalize":
                raise RuntimeError("finalize failed")

    monkeypatch.setattr(
        module, "initialize_manager", lambda *_: (Manager(), str(temporary))
    )
    args = ([str(original)], None, None, True, None, None, 1000000, None)
    if failure:
        with pytest.raises(RuntimeError):
            module.main(*args)
        assert original.read_text() == "original"
    else:
        module.main(*args)
        assert original.read_text() == "updated"
        assert saved == [(1000100 + i, 2, i) for i in range(40)]
    output = capsys.readouterr()
    assert "100%" in output.out if not failure else "0%" in output.out
    assert output.err == ""


def test_offset_paths_only_change_basename(monkeypatch, tmp_path):
    module = load_script(monkeypatch, "larcv_inject_run_number")
    source = tmp_path / "directory.root" / "input.root"
    monkeypatch.setattr(
        module.larcv,
        "IOManager",
        lambda _: SimpleNamespace(initialize=lambda: True),
        raising=False,
    )
    _, output = module.initialize_manager(str(source), None, True, None)
    assert output == str(source.with_name("input_tmp.root"))
    with pytest.raises(ValueError, match="same"):
        module.initialize_manager(str(source), str(source.parent / "."), False, None)


@pytest.mark.parametrize("name", ["larcv_find_run", "larcv_find_duplicates"])
def test_empty_file_does_not_supply_a_fabricated_event(monkeypatch, tmp_path, name):
    module = load_script(monkeypatch, name)
    closed = []
    tree = SimpleNamespace(GetEntries=lambda: 0)
    root = SimpleNamespace(Close=lambda: closed.append(True))
    monkeypatch.setattr(module, "TFile", lambda *_: root)
    monkeypatch.setattr(module, "get_tree_key", lambda *_: "particle_p_tree")
    monkeypatch.setattr(module, "get_tree", lambda *_: tree)
    args = (["empty.root"], None, str(tmp_path / "list.txt"))
    if name == "larcv_find_run":
        args += (1, None)
    else:
        args += (None,)
    with pytest.raises(ValueError, match="first event"):
        module.main(*args)
    assert closed == [True]


@pytest.mark.parametrize(
    "name",
    [
        "larcv_count_entries",
        "larcv_check_valid",
        "larcv_find_run",
        "larcv_find_duplicates",
        "larcv_tree_sizes",
    ],
)
def test_larcv_utilities_report_progress_on_stdout(monkeypatch, tmp_path, capsys, name):
    module = load_script(monkeypatch, name)
    monkeypatch.chdir(tmp_path)
    branch = SimpleNamespace(
        run=lambda: 1, subrun=lambda: 2, event=lambda: 3, size=lambda: 4
    )
    tree = SimpleNamespace(
        GetEntries=lambda: 2, GetEntry=lambda _: 1, particle_p_branch=branch
    )
    root = SimpleNamespace(
        Close=lambda: None,
        particle_p_tree=tree,
        GetListOfKeys=lambda: [SimpleNamespace(GetName=lambda: "particle_p_tree")],
    )
    monkeypatch.setattr(module, "TFile", lambda *_: root)
    args = (["a.root", "b.root"], None)
    output = str(tmp_path / "list.txt")
    if name == "larcv_count_entries":
        args += (None,)
    elif name == "larcv_check_valid":
        args += (output,)
    elif name == "larcv_find_run":
        args += (output, 1, None)
    elif name == "larcv_find_duplicates":
        args += (output, None)
    else:
        args += (["particle_p"],)
    module.main(*args)
    captured = capsys.readouterr()
    assert "100%" in captured.out
    assert captured.err == ""
    if name == "larcv_find_duplicates":
        assert Path(output).read_text() == "b.root\n"


def test_offset_initialization_failures_and_suffix(monkeypatch, tmp_path):
    module = load_script(monkeypatch, "larcv_inject_run_number")
    source = str(tmp_path / "input.root")
    monkeypatch.setattr(
        module.larcv,
        "IOManager",
        lambda _: SimpleNamespace(initialize=lambda: False),
        raising=False,
    )
    with pytest.raises(RuntimeError, match="initialize"):
        module.initialize_manager(source, None, False, "offset")
    monkeypatch.setattr(
        module.larcv, "IOManager", lambda _: SimpleNamespace(initialize=lambda: True)
    )
    _, output = module.initialize_manager(source, None, False, "offset")
    assert output == str(tmp_path / "input_offset.root")
    assert (
        module.build_parser()
        .parse_args(["-s", source, "--overwrite", "--offset", "1000000"])
        .offset
        == 1000000
    )


def test_tree_sizes_rejects_failed_entry_reads(monkeypatch, tmp_path):
    module = load_script(monkeypatch, "larcv_tree_sizes")
    monkeypatch.chdir(tmp_path)
    tree = SimpleNamespace(GetEntries=lambda: 1, GetEntry=lambda _: 0)
    monkeypatch.setattr(
        module, "TFile", lambda *_: SimpleNamespace(particle_p_tree=tree)
    )
    with pytest.raises(ValueError, match="Could not read"):
        module.main(["a.root"], None, ["particle_p"])

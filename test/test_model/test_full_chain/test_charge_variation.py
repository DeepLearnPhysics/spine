"""Integration tests for the pre-segmentation charge variation."""

import numpy as np
import pytest
import torch

from spine.constants import GHOST_SHP, PROT_PID
from spine.data import ClusterLabelBatch, Meta, TensorBatch, TensorData
from spine.geo import GeoManager
from spine.model.full_chain.model import FullChain
from spine.model.full_chain.providers.charge_variation import ChargeVariationStage
from spine.model.full_chain.state import ChainState


@pytest.fixture
def inputs(monkeypatch):
    """Two charged pairs and a ghost in a single SBND TPC."""
    monkeypatch.setattr(GeoManager, "_instance", None)
    GeoManager.initialize("sbnd", tag="sbndv2-6")
    coords = torch.zeros((5, 3))
    coords[:, 0] = torch.arange(5)
    meta = Meta(
        lower=np.full(3, -30.0),
        upper=np.full(3, 30.0),
        count=np.full(3, 200),
        size=np.full(3, 0.3),
    )
    data = TensorBatch.from_data_list(
        [TensorData(torch.tensor([[300.0, 11.0]] * 5), coords=coords)]
    )
    truth = TensorBatch.from_data_list(
        [TensorData(torch.tensor([1, 1, GHOST_SHP, 1, 1]), coords=coords)]
    )
    compact = TensorBatch(
        torch.tensor(
            [
                [0, 0, 0, 0, 1, 7, 0],
                [0, 1, 0, 0, 1, 7, 0],
                [0, 3, 0, 0, 1, 8, 1],
                [0, 4, 0, 0, 1, 8, 1],
            ],
            dtype=torch.float32,
        ),
        counts=[4],
        has_batch_col=True,
        coord_cols=(1, 2, 3),
    )
    labels = ClusterLabelBatch(
        compact, {"pid": TensorBatch(torch.tensor([PROT_PID, 2]), counts=[2])}
    )
    return dict(
        data=data,
        meta=[meta],
        seg_label=truth,
        clust_label=labels,
        sources=TensorBatch(torch.zeros((5, 2)), counts=[5]),
    )


def test_proton_recombination_before_calibration(inputs):
    """Vary proton charge after deghosting and calibrate the varied values."""
    stages = [
        dict(name="deghost", config={"mode": "label"}),
        dict(
            name="charge_variation",
            config=dict(
                use_labels=True,
                calibration={"gain": {"gain": 50.0}},
                nominal={"model": "mbox_ell", "efield": 0.5, "mbox_beta": 0.2},
                proton={"recombination": {"mbox_beta": 0.21}},
            ),
        ),
        dict(
            name="calibration",
            config=dict(mode="apply", calibration={"gain": {"gain": 2.0}}),
        ),
    ]
    result = FullChain(chain={"stages": stages})(**inputs)
    charge = result["data_adapt"].values.tensor
    assert torch.all(charge[:2] < 300.0)
    assert torch.all(charge[2:] == 300.0)
    torch.testing.assert_close(result["data_calib"].values.tensor, 2 * charge)
    assert result["orig_index"].index.tolist() == [0, 1, 3, 4]
    assert result["data_adapt"].feature(1).tensor.tolist() == [11.0] * 4
    assert torch.all(inputs["data"].values.tensor == 300.0)
    assert inputs["clust_label"][0].particle_indexes.tolist() == [0, 0, 1, 1]
    stages[1]["config"]["proton"]["recombination"] = {}
    identity = FullChain(chain={"stages": stages})(**inputs)
    assert torch.all(identity["data_adapt"].values.tensor == 300.0)


def test_unlabeled_variation(inputs):
    """Gain only enters the density estimate, including without detector sources."""
    inputs.pop("sources")
    inputs.pop("clust_label")
    stages = [
        dict(name="deghost", config={"mode": "label"}),
        dict(
            name="charge_variation",
            config=dict(
                calibration={"gain": {"gain": 2.0}},
                default={"response_func": "1+x/10000"},
            ),
        ),
    ]
    result = FullChain(chain={"stages": stages})(**inputs)
    torch.testing.assert_close(
        result["data_adapt"].values.tensor, torch.full((4,), 360.0)
    )


def test_variation_guards(inputs):
    """Reject missing truth, ambiguous units and incompatible placement."""
    cfg = dict(default={"scale": 1.1})
    for calibration in (
        {},
        {"gain": {"gain": 2.0}, "gain_applied": True},
        {"gain": {"gain": 2.0}, "recombination": {"efield": 0.5}},
    ):
        with pytest.raises(ValueError, match="gain"):
            ChargeVariationStage("vary", calibration, **cfg)
    with pytest.raises(ValueError, match="use_labels"):
        ChargeVariationStage("vary", {"gain_applied": True}, proton={"scale": 1.0})
    stage = ChargeVariationStage("vary", {"gain_applied": True}, **cfg)
    state = ChainState(**inputs)
    with pytest.raises(ValueError, match="deghosting"):
        stage(state)
    state.products["point_data"] = state.require("point_data").select(
        torch.ones(5, dtype=torch.bool)
    )
    inputs["meta"][0].size[2] = 0.4
    with pytest.raises(ValueError, match="cubic"):
        stage(state)
    state.products["meta"] = []
    with pytest.raises(ValueError, match="Metadata"):
        stage(state)


def test_empty_event_and_missing_particle_table(inputs):
    """Empty retained events are valid, but label mode needs particle metadata."""
    state = ChainState(**inputs)
    state.products["point_data"] = state.require("point_data").select(
        torch.zeros(5, dtype=torch.bool)
    )
    stage = ChargeVariationStage(
        "vary", {"gain_applied": True}, use_labels=True, proton={"scale": 1.1}
    )
    assert stage(state).products["point_data"].data.tensor.shape[0] == 0
    data = inputs["clust_label"].data
    state.products["clust_label"] = ClusterLabelBatch(
        TensorBatch(
            data.tensor[:, :6], counts=[4], has_batch_col=True, coord_cols=(1, 2, 3)
        )
    )
    with pytest.raises(ValueError, match="particle information"):
        stage(state)


def test_residual_ghost_inherits_proton_response(inputs):
    """Predicted selection drops one proton and retains its touching truth ghost."""
    state = ChainState(**inputs)
    state.products["point_data"] = state.require("point_data").select(
        torch.tensor([False, True, True, False, True])
    )
    stage = ChargeVariationStage(
        "vary", {"gain_applied": True}, use_labels=True, proton={"scale": 1.1}
    )
    varied = stage(state).products["point_data"]
    torch.testing.assert_close(
        varied.data.values.tensor, torch.tensor([330.0, 330.0, 300.0])
    )
    assert state.require("clust_label").data.counts.tolist() == [4]


@pytest.mark.parametrize(
    "selection,expected",
    [("truth", [330.0, 300.0, 300.0]), ("unassigned", [300.0, 330.0, 300.0])],
)
@pytest.mark.parametrize("use_labels", [False, True])
def test_selection_precedes_label_propagation(inputs, selection, expected, use_labels):
    """The retained ghost can inherit proton PID but never original ownership."""
    state = ChainState(**inputs)
    state.products["point_data"] = state.require("point_data").select(
        torch.tensor([False, True, True, False, True])
    )
    response = {"proton" if use_labels else "default": {"scale": 1.1}}
    stage = ChargeVariationStage(
        "vary",
        {"gain_applied": True},
        selection=selection,
        use_labels=use_labels,
        **response,
    )
    varied = stage(state).products["point_data"]
    torch.testing.assert_close(varied.data.values.tensor, torch.tensor(expected))


def test_selected_variations_then_nominal_calibration(inputs):
    """Both variations see original labels while nominal calibration applies to all."""
    inputs["clust_label"].data.tensor[3, -1] = -1
    stages = [
        dict(name="deghost", config={"mode": "label"}),
        dict(
            name="charge_variation",
            config=dict(
                selection="truth",
                calibration={"gain_applied": True},
                default={"scale": 2.0},
            ),
        ),
        dict(
            name="diffusion",
            config=dict(selection="truth", sigma=0.0, threshold=500.0, normalize=True),
        ),
        dict(
            name="calibration",
            config=dict(mode="apply", calibration={"gain": {"gain": 3.0}}),
        ),
    ]
    result = FullChain(chain=dict(stages=stages))(**inputs)
    charge = torch.tensor([600.0, 600.0, 600.0, 300.0])
    torch.testing.assert_close(result["data_adapt"].values.tensor, charge)
    torch.testing.assert_close(result["data_calib"].values.tensor, charge * 3)

"""Diffusion in the full reconstruction chain."""

import numpy as np
import pytest
import torch

from spine.constants import GHOST_SHP
from spine.data import ClusterLabelBatch, Meta, TensorBatch, TensorData
from spine.model.full_chain.model import FullChain


def test_diffusion_chain():
    """Deghost, diffuse, calibrate and segment two events including an empty one."""
    meta = Meta(
        lower=np.zeros(3), upper=np.full(3, 5.0), count=np.full(3, 5), size=np.ones(3)
    )
    coords = torch.tensor([[1.0, 2.0, 2.0], [2.0, 2.0, 2.0], [3.0, 2.0, 2.0]])

    def batch(x):
        return TensorBatch.from_data_list(
            [TensorData(x, coords=coords), TensorData(x[:0], coords=coords[:0])]
        )

    data = batch(torch.tensor([[3.0, 8.0], [20.0, 9.0], [5.0, 7.0]]))
    seg = batch(torch.tensor([1.0, GHOST_SHP, 0.0]))
    compact = TensorBatch.from_data_list(
        [
            TensorData(torch.tensor([[3.0, 1.0], [5.0, 2.0]]), coords=coords[::2]),
            TensorData(torch.empty((0, 2)), coords=coords[:0]),
        ]
    )
    clust = ClusterLabelBatch(compact)
    sources = TensorBatch(torch.zeros((3, 2)), [3, 0])
    stages = [
        dict(name="deghost", config={"mode": "label"}),
        dict(name="diffusion", config={"sigma": [0.5, 0, 0]}),
        dict(name="calibration", config={"mode": "label"}),
        dict(name="segmentation", config={"mode": "label"}),
    ]
    inputs = dict(
        data=data,
        meta=[meta, meta],
        sources=sources,
        seg_label=seg,
        clust_label=clust,
        energy_label=TensorBatch(torch.tensor([6.0, 40.0, 10.0]), [3, 0]),
    )
    result = FullChain(chain=dict(stages=stages))(**inputs)
    assert "orig_index" not in result
    charge = result["data_adapt"]
    assert charge.counts.tolist() == [5, 0]
    assert charge.values.tensor.sum().item() == pytest.approx(8)
    assert result["seg_pred"].tensor.tolist() == [1, 1, 0, 0, 0]
    assert result["sources_adapt"].counts.tolist() == [5, 0]
    assert result["clust_label_diffused"][0].cluster_ids.tolist() == [1, 1, 2, 2, 2]
    torch.testing.assert_close(
        result["data_calib"].values.tensor, 2 * charge.values.tensor
    )
    links = result["diffusion_map"][0]
    assert set(links[:, 1].tolist()) == {0, 2}
    assert data.counts.tolist() == [3, 0]
    with pytest.raises(ValueError, match="after deghosting"):
        FullChain(chain=dict(stages=stages[1:]))(**inputs)


def test_mapping_across_events_without_labels():
    """Transport links reference event-local original rows even with repeats."""
    from spine.data import IndexBatch

    meta = Meta(
        lower=np.zeros(3), upper=np.full(3, 5.0), count=np.full(3, 5), size=np.ones(3)
    )
    data = TensorBatch.from_data_list(
        [
            TensorData(torch.tensor([q]), coords=torch.tensor([[2.0, 2.0, 2.0]]))
            for q in (4.0, 7.0)
        ]
    )
    original = IndexBatch(torch.tensor([1, 5]), spans=[3, 4], counts=[1, 1])
    chain = FullChain(
        chain={"stages": [dict(name="diffusion", config=dict(sigma=[0.5, 0, 0]))]}
    )
    result = chain(data=data, meta=[meta, meta], orig_index=original)
    for i, index in enumerate((1, 2)):
        links = result["diffusion_map"][i]
        assert set(links[:, 1].tolist()) == {index}
        np.testing.assert_allclose(
            links[:, 2].numpy() * data.values[i].item(),
            result["data_adapt"].values[i].numpy(),
            rtol=1.0e-6,
        )
    with pytest.raises(ValueError, match="Metadata"):
        chain(data=data, meta=[], orig_index=original)


def test_normalize_per_image():
    """Different threshold losses in a batch must not couple the events."""
    from spine.data import IndexBatch

    meta = Meta(
        lower=np.zeros(3), upper=np.full(3, 5.0), count=np.full(3, 5), size=np.ones(3)
    )
    coords = torch.tensor([[1.0, 2.0, 2.0], [3.0, 2.0, 2.0]])
    data = TensorBatch.from_data_list(
        [TensorData(torch.tensor(q), coords=coords) for q in ([1.0, 9.0], [3.0, 7.0])]
    )
    original = IndexBatch(torch.arange(4), spans=[2, 2], counts=[2, 2])
    chain = FullChain(
        chain={
            "stages": [
                dict(
                    name="diffusion",
                    config=dict(sigma=0.0, threshold=2.0, normalize=True),
                )
            ]
        }
    )
    result = chain(data=data, meta=[meta, meta], orig_index=original)
    assert result["data_adapt"].counts.tolist() == [1, 2]
    torch.testing.assert_close(
        result["data_adapt"].values.tensor, torch.tensor([10.0, 3.0, 7.0])
    )
    assert result["diffusion_map"][0][0, 2].item() == pytest.approx(10 / 9)

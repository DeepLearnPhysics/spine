"""PIMM charge/label alignment, truth and malformed-input regression tests."""

import copy

import numpy as np
import pytest

from spine.io.parse.pimm import (
    PIMMClusterLabelParser,
    PIMMEventInfoParser,
    PIMMMetaParser,
    PIMMParticleCoordsParser,
    PIMMParticleGraphParser,
    PIMMParticleParser,
    PIMMParticlePointsParser,
    PIMMSegmentationParser,
    PIMMTensorParser,
)


def test_radiative_michel_fragment(raw):
    """Radiation stays shower, while overlapping Michel ionization wins."""
    table = raw["pimm"]["particle"]
    table["fragment_sem_type"][:] = [4, 1, 5]
    table["fragment_instance"][:] = 0
    table["instance_sem_type"][:] = [4, -1, -1]
    table["motif"][:] = [2, 2, 4]
    hits = raw["pimm"]["image"]
    hits["instance_particle"][:4] = 0
    hits["segment_motif"][:4] = [[2], [2], [4], [2]]
    # Put the more highly charged shower contribution first at the overlap.
    hits["instance_fragment"][[0, 3]] = [[1], [0]]
    hits["segment_fragment"][:4] = [[0], [0], [4], [2]]
    hits["energy"][[0, 3]] = [[9], [2]]
    seg = PIMMSegmentationParser("float32", voxel_size_mm=1)(raw)
    clust = PIMMClusterLabelParser("float32", voxel_size_mm=1)(raw)
    np.testing.assert_array_equal(seg.features[:, 0], [2, 0, 4, -1])
    np.testing.assert_array_equal(clust.features[:, 0], [11, 3, 4, -1])
    np.testing.assert_array_equal(clust.features[:, 1], [0, 1, 2, -1])
    np.testing.assert_array_equal(clust.particles["shape"], [2, 0, 4])
    np.testing.assert_array_equal(clust.particles["group"], [0, 0, 0])
    ppn = PIMMParticlePointsParser("float32", voxel_size_mm=1)(raw)
    np.testing.assert_array_equal(ppn.features[:, 0], [2])


def test_aligned_charge_and_truth(raw):
    """Charge overlaps share winners; unknown inputs keep an ignored target."""
    parser = PIMMTensorParser("float32", voxel_size_mm=1, include_unlabeled=True)
    data = parser(raw)
    seg = PIMMSegmentationParser("float32", voxel_size_mm=1, include_unlabeled=True)(
        raw
    )
    clust = PIMMClusterLabelParser("float32", voxel_size_mm=1, include_unlabeled=True)(
        raw
    )
    np.testing.assert_array_equal(data.features[:, 0], [11, 3, 4, -1])
    np.testing.assert_array_equal(seg.features[:, 0], [1, 0, 4, -1])
    np.testing.assert_array_equal(data.coords, clust.coords)
    np.testing.assert_array_equal(data.coords, seg.coords)
    np.testing.assert_array_equal(clust.particles["particle"], [0, 1, 2])
    np.testing.assert_array_equal(clust.particles["interaction"], [0, 0, 0])
    np.testing.assert_array_equal(clust.particles["pid"], [2, 0, 2])
    assert (
        PIMMMetaParser("float32", voxel_size_mm=1, include_unlabeled=True)(raw)
        is data.meta
    )
    assert len(raw["_pimm_prepared"]) == 1
    particles = PIMMParticleParser("float32", voxel_size_mm=1, include_unlabeled=True)(
        raw
    )
    assert all(np.isnan(p.energy_deposit) for p in particles)
    assert particles[0].parent_track_id == -1
    assert particles[1].pid == 0
    assert particles[0].interaction_primary == 1
    np.testing.assert_array_equal(particles[0].children_id, [1, 2])
    np.testing.assert_array_equal(
        PIMMParticleGraphParser("float32")(raw).index, [[0, 0], [1, 2]]
    )
    identity = PIMMEventInfoParser("float32")(raw)
    assert identity.features.shape == (1, 2)
    assert 12345 in identity.features


def test_endpoints_and_missing_ancestry(raw):
    """Missing endpoints remain unknown; -1 never indexes the final row."""
    table = raw["pimm"]["particle"]
    table["first_pos"][2] = np.nan
    table["ancestor"][2] = table["parent"][2] = -1
    table["fragment_instance"][2] = -1
    coords = PIMMParticleCoordsParser("float32", voxel_size_mm=1)(raw)
    assert np.isnan(coords.coordinate_data[2]).all()
    particles = PIMMParticleParser("float32", voxel_size_mm=1)(raw)
    assert particles[2].ancestor_track_id == -1
    ppn = PIMMParticlePointsParser("float32", voxel_size_mm=1)(raw)
    assert len(ppn.coords) == 3
    assert ppn.features.shape[1] == 3
    assert set(coords.coordinate_groups) == {"start", "end"}


def test_empty_event(raw):
    """Empty point clouds and tables retain stable dimensions."""
    event = raw["pimm"]
    for key, value in event["image"].items():
        if isinstance(value, np.ndarray):
            event["image"][key] = value[:0]
    for key, value in event["particle"].items():
        event["particle"][key] = value[:0]
    for parser in (
        PIMMTensorParser,
        PIMMSegmentationParser,
        PIMMClusterLabelParser,
        PIMMParticleCoordsParser,
        PIMMParticlePointsParser,
    ):
        assert len(parser("float32")(raw).features) == 0
    assert len(PIMMParticleParser("float32")(raw)) == 0
    assert PIMMParticleGraphParser("float32")(raw).index.shape == (2, 0)


def test_endpoint_time_projection(raw):
    """Use each endpoint's physical volume and time, preserving source truth."""
    metadata = raw["pimm"]["metadata"]
    metadata["pixel_geometry"] = [
        dict(x_min_mm=-10, x_max_mm=0, drift_direction=-1, drift_velocity_mm_us=2),
        dict(x_min_mm=0, x_max_mm=10, drift_direction=1, drift_velocity_mm_us=2),
    ]
    positions = np.array(
        [
            [-5, 1, 2, 1000],
            [5, 1, 2, 2000],
            [5, 1, 2, -1000],
            [0, 1, 2, 1000],
            [11, 1, 2, 1000],
            [5, 1, 2, np.nan],
            [5, np.nan, 2, 1000],
        ]
    )
    original = positions.copy()
    parser = PIMMParticleCoordsParser("float32", correct_endpoint_times=True)
    shifted = parser.project_endpoints(positions, metadata)
    np.testing.assert_allclose(shifted[:3, :3], [[-3, 1, 2], [1, 1, 2], [7, 1, 2]])
    assert np.isnan(shifted[3:, :3]).all()
    np.testing.assert_array_equal(shifted[:, 3], positions[:, 3])
    np.testing.assert_array_equal(positions, original)
    np.testing.assert_array_equal(
        PIMMParticleCoordsParser("float32").project_endpoints(positions, metadata),
        original,
    )
    assert parser.project_endpoints(positions[:0], metadata).shape == (0, 4)


@pytest.mark.parametrize(
    "field,value",
    [
        ("x_min_mm", np.nan),
        ("x_max_mm", -1),
        ("drift_direction", 0),
        ("drift_velocity_mm_us", 0),
    ],
)
def test_endpoint_time_projection_invalid_geometry(raw, field, value):
    """Reject incomplete or invalid drift metadata rather than guess a shift."""
    geometry = dict(x_min_mm=0, x_max_mm=10, drift_direction=1, drift_velocity_mm_us=2)
    geometry[field] = value
    parser = PIMMParticleCoordsParser("float32", correct_endpoint_times=True)
    for volumes in ([geometry], []):
        with pytest.raises(ValueError, match="valid pixel drift"):
            parser.project_endpoints(np.zeros((1, 4)), {"pixel_geometry": volumes})


def test_corrected_endpoint_products_agree(raw):
    """PPN, coordinate labels and truth use one transform without shifting hits."""
    geometry = raw["pimm"]["metadata"]["pixel_geometry"][0]
    geometry.update(x_min_mm=0, x_max_mm=10, drift_velocity_mm_us=1)
    table = raw["pimm"]["particle"]
    table["first_pos"][0, 3] = 1000
    table["last_pos"][0, 3] = 500
    original = copy.deepcopy(raw)
    kwargs = dict(dtype="float32", voxel_size_mm=1, correct_endpoint_times=True)
    coords = PIMMParticleCoordsParser(**kwargs)(raw)
    particles = PIMMParticleParser(**kwargs)(raw)
    ppn = PIMMParticlePointsParser(**kwargs)(raw)
    np.testing.assert_allclose(coords.coordinate_data[0], [1.5, 0.5, 0.5, 3, 0.5, 0.5])
    np.testing.assert_allclose(ppn.coords[:2], coords.coordinate_data[0].reshape(2, 3))
    np.testing.assert_allclose(particles[0].first_step, coords.coordinate_data[0, :3])
    np.testing.assert_allclose(particles[0].last_step, coords.coordinate_data[0, 3:])
    unshifted = PIMMParticleParser("float32", voxel_size_mm=1)(raw)
    np.testing.assert_array_equal(particles[0].position, unshifted[0].position)
    np.testing.assert_array_equal(particles[0].end_position, unshifted[0].end_position)
    np.testing.assert_array_equal(
        table["first_pos"], original["pimm"]["particle"]["first_pos"]
    )
    np.testing.assert_array_equal(
        PIMMTensorParser(**kwargs)(raw).coords,
        PIMMTensorParser("float32", voxel_size_mm=1)(original).coords,
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(voxel_size_mm=0),
        dict(voxel_size_mm=np.nan),
        dict(origin_mm=(0, 0)),
        dict(origin_mm=(0, np.inf, 0)),
    ],
)
def test_invalid_grid(kwargs):
    """Reject grids that cannot define a detector-to-voxel transform."""
    with pytest.raises(ValueError):
        PIMMTensorParser("float32", **kwargs)


@pytest.mark.parametrize(
    "part,key,value",
    [
        ("image", "readout_type", "wire"),
        ("image", "segment_fragment", np.array([0])),
        ("image", "segment_fragment", np.array([0, 1, 2, 3, 5])),
        ("metadata", "pixel_geometry", None),
        ("metadata", "hit_x_from", "true_t0"),
        ("metadata", "hit_energy", "energy"),
        ("image", "energy", np.array([[np.nan]] * 5)),
        ("image", "instance_fragment", np.array([[99]] * 5)),
        ("particle", "fragment_sem_type", np.array([1, 8, 2])),
        ("particle", "fragment_sem_type", np.array([1, 2])),
        ("image", "energy", np.array([[1.0]])),
    ],
)
def test_invalid_event(raw, part, key, value):
    """Reject unsupported geometry, corrupt references and misaligned arrays."""
    raw["pimm"][part][key] = value
    with pytest.raises(ValueError):
        PIMMTensorParser("float32")(raw)


def test_batch_and_truth_round_trip(raw, tmp_path):
    """Particle references shift per event and physical truth survives HDF5."""
    from spine.config.factory import instantiate
    from spine.construct import BuildManager
    from spine.io.collate import CollateAll
    from spine.io.dataset import PIMMDataset
    from spine.io.read import HDF5Reader
    from spine.io.unwrap import Unwrapper
    from spine.io.write import HDF5Writer

    from .conftest import FULL_SCHEMA

    events = []
    for index in range(2):
        trees = copy.deepcopy(raw)
        event = {
            key: instantiate(
                PIMMDataset.parser_dict,
                dict(cfg, voxel_size_mm=1) if key != "event_info" else cfg,
                dtype="float32",
            )(trees)
            for key, cfg in FULL_SCHEMA.items()
        }
        # Unlabelled hits do not contribute to truth objects.
        event["index"] = index
        events.append(event)
    batch = CollateAll(data_keys=events[0])(events)
    restored = Unwrapper()(batch)
    BuildManager(True, True, True, mode="truth", units="cm")(restored)
    assert len(restored["truth_particles"][0]) > 0
    assert restored["truth_particles"][0][0].units == "cm"
    path = tmp_path / "truth.h5"
    writer = HDF5Writer(
        file_name=str(path),
        keys=list(FULL_SCHEMA)
        + ["truth_fragments", "truth_particles", "truth_interactions"],
        format_version=2,
    )
    writer(restored, {})
    writer.finalize()
    writer.close()
    reloaded = HDF5Reader(file_keys=str(path))[0]
    assert len(reloaded["truth_particles"]) == len(restored["truth_particles"][0])


def test_unavailable_truth_and_ppn_rejection(raw):
    """Unknown vertices and unsupported or missing endpoints do not become targets."""
    event = raw["pimm"]
    event["interaction"] = {}
    table = event["particle"]
    table.pop("parent_track_id")
    table["instance_sem_type"][0] = 5
    table["first_pos"][1] = np.nan
    assert len(PIMMParticlePointsParser("float32")(raw).features) == 0
    assert all(
        np.isnan(p.ancestor_position).all() for p in PIMMParticleParser("float32")(raw)
    )


def test_opposite_drift_volumes(raw):
    """Different anode faces map identical ticks to opposite physical positions."""
    geometry = raw["pimm"]["metadata"]["pixel_geometry"]
    geometry.append(
        dict(geometry[0], x_anode_mm=10.0, drift_direction=1, reference_tick=1.0)
    )
    hits = raw["pimm"]["image"]
    hits["planes"].append("volume_1_Pixel")
    hits["plane_id"][1] = 1
    positions = PIMMTensorParser._coordinates(hits, raw["pimm"]["metadata"])
    np.testing.assert_allclose(positions[0], [0.5, 0.5, 0.5])
    np.testing.assert_allclose(positions[1], [9.5, 0.5, 0.5])
    geometry[0].update(reference_tick=810.0, mm_per_tick=0.8)
    hits["coord"][0, 2] = 810
    positions = PIMMTensorParser._coordinates(hits, raw["pimm"]["metadata"])
    np.testing.assert_allclose(positions[0], [0.4, 0.5, 0.5])


def test_repeated_bin_projection(raw):
    """Match upstream even for swapped planes, signed ticks and fractional bins."""
    from pimm_data import pixel_hits_to_mm

    meta = raw["pimm"]["metadata"]
    geometry = meta["pixel_geometry"]
    geometry.append(
        dict(geometry[0], x_anode_mm=10.0, drift_direction=1, reference_tick=810.0)
    )
    hits = raw["pimm"]["image"]
    hits["planes"] = ["volume_1_Pixel", "volume_0_Pixel"]
    hits["plane_id"] = np.tile([0, 1], 32768).astype(np.int32)
    hits["coord"] = np.tile([[5, 3, -1], [1, 4, 810]], (32768, 1)).astype(np.float32)
    for tick in (-1, 1.5, 100000):
        hits["coord"][0, 2] = tick
        np.testing.assert_array_equal(
            PIMMTensorParser._coordinates(hits, meta), pixel_hits_to_mm(hits, geometry)
        )
    hits["coord"][0, 2] = np.nan
    with pytest.raises(ValueError, match="finite"):
        PIMMTensorParser._coordinates(hits, meta)
    hits["coord"][0, 2] = 0
    hits["plane_id"][0] = -1
    with pytest.raises(ValueError, match="plane index"):
        PIMMTensorParser._coordinates(hits, meta)


def test_unlabelled_voxels_excluded_for_training(raw):
    """Explicit truth filtering retains charge in labelled overlaps."""
    tensor = PIMMTensorParser("float32", voxel_size_mm=1, include_unlabeled=False)(raw)
    labels = PIMMSegmentationParser(
        "float32", voxel_size_mm=1, include_unlabeled=False
    )(raw)
    np.testing.assert_array_equal(tensor.features[:, 0], [11, 3, 4])
    assert np.all(labels.features >= 0)
    raw["pimm"]["image"]["instance_fragment"][:] = -1
    raw["pimm"]["image"]["segment_fragment"][:] = -1
    raw.pop("_pimm_prepared")
    assert len(PIMMTensorParser("float32", include_unlabeled=False)(raw).features) == 0


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("size", [1000, 6000])
def test_voxel_ids_preserve_triplet_grouping(wide, size):
    """Integer grouping and overflow fallback preserve charge and tie ownership."""
    rng = np.random.default_rng(123)
    points = rng.integers(-20, 20, size=(size, 3)).astype(float)
    points[size // 2 :] = points[: size // 2]
    if wide:
        # Individually representable coordinates, but an extent product > int64.
        points[:2] = [[-1e9, -1e9, -1e9], [1e9, 1e9, 1e9]]
    values = rng.normal(size=len(points))
    shapes = rng.integers(-1, 5, size=len(points))
    parser = PIMMTensorParser(
        "float32", voxel_size_mm=(1, 2, 3), origin_mm=(-0.5, 0.25, 1.5)
    )
    result = parser._voxelize(points, values, shapes)
    cells = np.floor((points - parser.origin) / parser.size).astype(np.int64)
    coords, inverse = np.unique(cells - cells.min(axis=0), axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    ranks = np.full(len(points), 5)
    for rank, shape in enumerate((1, 2, 0, 3, 4)):
        ranks[shapes == shape] = rank
    order = np.lexsort((np.arange(len(points)), ranks, inverse))
    winner = order[np.r_[True, np.diff(inverse[order]) != 0]]
    np.testing.assert_array_equal(result["coords"], coords)
    np.testing.assert_array_equal(
        result["energy"], np.bincount(inverse, weights=values)
    )
    np.testing.assert_array_equal(result["winner"], winner)


def test_particle_children_and_missing_parent_fields(raw):
    """Children stay ordered, roots exclude themselves, missing parents stay missing."""
    table = raw["pimm"]["particle"]
    table["parent"] = np.array([2, -1, 2])
    table["ancestor"] = np.array([2, -1, 2])
    del table["parent_track_id"]
    result = PIMMParticleParser("float32", voxel_size_mm=1)(raw)
    np.testing.assert_array_equal(result[2].children_id, [0])
    assert len(result[0].children_id) == len(result[1].children_id) == 0
    assert result[0].parent_track_id == table["track_id"][2]
    assert result[1].parent_pdg_code == table["parent_pdg"][1]
    assert result[1].parent_track_id == -1


@pytest.mark.parametrize("plane", [-1, 1.5, 999])
def test_bad_plane(raw, plane):
    """Reject invalid geometry lookups before reading outside the plane table."""
    hits = raw["pimm"]["image"]
    hits["plane_id"] = np.full(len(hits["coord"]), plane)
    with pytest.raises(ValueError, match="plane index"):
        PIMMTensorParser("float32")(raw)


@pytest.mark.parametrize("size", [0, 1, 4096, 20000])
def test_voxel_key_limits(size):
    """Keep distinct packed keys, sorted corners and earliest ties on collisions."""
    parser = PIMMTensorParser("float32", voxel_size_mm=1)
    cells = np.zeros((size, 3))
    if size:
        cells[0] = (1 << 20) - 1
        cells[-1] = -(1 << 20)
    result = parser._voxelize(cells, np.ones(size), np.full(size, -1))
    unique, first, counts = np.unique(
        cells, axis=0, return_index=True, return_counts=True
    )
    np.testing.assert_array_equal(result["winner"], first)
    np.testing.assert_array_equal(result["energy"], counts)
    if size:
        np.testing.assert_array_equal(result["coords"], unique - unique.min(axis=0))


def test_bad_voxel_inputs():
    """Reject row misalignment and invalid labels before assigning owners."""
    parser = PIMMTensorParser("float32")
    points = np.zeros((5000, 3))
    values = np.ones(5000)
    labels = np.full(5000, 5)
    with pytest.raises(ValueError, match="row counts"):
        parser._voxelize(points, values, labels[:-1])
    with pytest.raises(ValueError, match="Invalid label"):
        parser._voxelize(points, values, labels)

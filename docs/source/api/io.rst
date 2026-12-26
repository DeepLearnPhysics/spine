Input/Output Module
===================

The ``spine.io`` module handles data ingress and egress for SPINE jobs. It
provides readers and writers for event data, parsers that translate raw
storage products into SPINE parser objects, and the dataset/collation tools
used during model training and inference.

.. currentmodule:: spine.io

.. automodule:: spine.io
   :no-members:

Overview
--------

The I/O layer is organized into a few cooperating pieces:

- **Readers** expose event products from on-disk formats such as HDF5 and
  LArCV.
- **Writers** persist flat outputs and transactional cache stages.
- **Parsers** convert raw reader outputs into SPINE parser products used by
  downstream code.
- **Datasets** combine readers and parsers into framework-neutral event
  products. They may be traversed directly or passed to a PyTorch loader.
- **Pipeline utilities** add batching, collation, sampling, and unwrapping for
  model workflows.

This is the first stage of the driver pipeline and the point where external
detector data is mapped into SPINE's internal data structures.

Manager
-------

.. autosummary::
   :toctree: generated

   manager.IOManager

File Readers
------------

.. autosummary::
   :toctree: generated

   read.HDF5Reader
   read.PIMMReader
   read.LArCVReader
   read.CacheReader

.. _pimm-input:

PIMM detector input
-------------------

Use ``provider: pimm`` for a doraemon production campaign. ``PIMMReader``
delegates file discovery, event alignment, pixel decoding, readout selection
and truth associations to ``pimm_data.JAXTPCDataset``. The campaign's ``data``
directory contains ``jaxtpc_pixel`` and ``supera_pixel`` subdirectories. No
intermediate label conversion is needed. Files can remain on a shared filesystem;
the loader does not download remote campaigns.

Install ``spine[pimm]``. The optional extra includes PyTorch, ``pimm-data`` and
HDF5 compression filters. The provisional dependency is pinned to commit
``7fbd06649294227038a923d3955464a9739c7280``; an upstream release is still required
before official adoption. See the `upstream examples
<https://github.com/OmarAlterkait/pimm-data/tree/7fbd06649294227038a923d3955464a9739c7280/examples/doraemon>`_.

.. code-block:: yaml

   io:
     dataset:
       provider: pimm
       data_root: /path/to/doraemon_2026_f3_10k/data
       tasks: j000000-000004
       input_mode: hits
       schema:
         data: {provider: tensor, voxel_size_mm: 4.32}
         seg_label: {provider: segmentation, voxel_size_mm: 4.32}
         clust_label: {provider: cluster_label, voxel_size_mm: 4.32}
         particles: {provider: particle, voxel_size_mm: 4.32}
         coord_label: {provider: particle_coords, voxel_size_mm: 4.32}
         ppn_label: {provider: particle_points, voxel_size_mm: 4.32}
         meta: {provider: meta, voxel_size_mm: 4.32}
         graph_label: {provider: particle_graph, voxel_size_mm: 4.32}
         event_info: {provider: event_info}

``tasks`` accepts task tokens or glob patterns. PIMM rejects incomplete pairs;
SPINE entry selection (``n_entry``, ``n_skip``, ``entry_list``) follows indexing.
There are two image choices:

* ``input_mode: sensor`` retains the actual sensor image. PIMM assigns
  each cell the label of its largest absolute hit contribution. Sensor cells
  with no stored contribution remain unlabelled.
* ``input_mode: hits`` (default) reads per-group contributions. ``on_sensor_only: true``
  (default) delegates readout selection to PIMM before voxel aggregation.
  Set it to false only for diagnostics of all contributions.

Both modes read hits, Supera labels and step-deposit files for group counts.
Sensor mode and the default hits selection also read sensor files.
The image includes ``segment_fragment``, ``segment_motif``, ``instance_fragment``
and ``instance_particle``. SPINE reads PID and interaction information from the
particle table instead of expanding ``segment_pid`` and ``instance_interaction``
on every hit.

Each upstream reader keeps at most 16 shard files open per worker, for a
maximum of 64 cached files with all four readers active.

Coordinates, charge and supervision
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The 3D parsers currently require **pixel hits**. Upstream can read wire hits,
but a wire/tick pair does not define a unique 3D point; these parsers reject
wire input instead of interpreting its indexes as detector coordinates.

``pimm_data.pixel_hits_to_mm`` maps pixel indexes ``(py, pz, tick)`` to
nominal bin centers using the label shard's ``pixel_geometry``, reference
tick and drift sign. For large clouds with repeated integer bins, SPINE
uses the same helper to build a per-plane lookup table.
``hit_x_from=nominal`` and ``hit_energy=charge`` are required.
Hit coordinates are not shifted using truth times.

All spatial parsers share ``voxel_size_mm`` (default 3) and ``origin_mm``
(default zero). Each event's integer grid is translated to nonnegative
coordinates; the shared ``Meta`` retains its absolute position in cm.
Conflicting parser grids are rejected.

Voxel grouping uses collision-free integer cell IDs while preserving the
lexicographic coordinate order. For large contribution lists, a cached Numba
kernel hashes the IDs and sorts only the distinct cells; small events use
NumPy directly to avoid JIT startup. Grids whose extent product cannot fit in a
signed 64-bit ID fall back to coordinate-triplet grouping. A grouped minimum
selects label owners by semantic precedence and source row without a second
sort. Shared voxelization and label preparation run once per event and grid,
then all parsers reuse them.
Particle child lists are built in one pass rather than scanning all parents
for each particle. These optimizations preserve charge sums and label ownership.

* The tensor sums signed source amplitudes, not MeV. In f3 pixel files the
  amplitudes are mean induced current in electrons/us per 0.5 us tick. SPINE
  does not multiply by tick duration or calibrate them into deposited energy.
* Segmentation uses PIMM's ``segment_fragment`` target. The cluster
  sidecar maps ``fragment_sem_type`` to a shape for every particle row.
  For example, radiation from a Michel electron
  can form a shower fragment while retaining its Michel instance ID.
  Overlaps follow SPINE's ``SHAPE_PREC`` (track, Michel, shower, delta, LE),
  with source order breaking ties. PPN targets use the instance shape.
  Regenerate caches made with the earlier ``segment_motif`` convention.
* Unlabelled sensor cells are retained by default (``include_unlabeled: true``).
  Generic SPINE segmentation currently rejects target -1. Events with unknown
  targets require an explicit loss/evaluation mask; they cannot be assumed
  trainable merely because their readout was selected.
  Setting ``include_unlabeled: false`` on every spatial parser enables a
  labelled-only diagnostic, but changes the input using truth and is not a
  detector-inference selection. LE ownership is retained (``le_is_stuff=False``).
* Fragment, instance, ancestor and graph references use event-local rows of
  the PIMM particle table. SPINE collation applies the batch offsets.
* Coordinate labels contain one start/end pair per particle-table row. Stored
  collected-step positions use the shared transform; missing endpoints remain
  NaN. No deposit-derived or track-creation substitute is used. PPN includes
  finite, in-image instance starts and track ends.
* Particle PID is mapped from PDG to SPINE's classes. Primary flags and
  genealogy use the upstream table; interaction vertices use the host
  instance's interaction. Missing ancestry is never indexed through ``-1``.
* Particle deposited energy is unavailable from these hit/label products and
  remains NaN. Initial energy and momentum retain MeV and MeV/c. Generator
  neutrino information is unavailable. The ``event_info`` product preserves
  the upstream event ID, source entry and stored job ID/job-event attributes,
  without invented run/subrun values.

Truth construction uses the complete schema above with:

.. code-block:: yaml

   build:
     mode: truth
     units: cm

Known limitations and validation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Missing fragment endpoints can reduce primary/orientation supervision.
By default, endpoints remain in the physical detector frame while the readout
uses nominal drift coordinates. For temporary training studies, set
``correct_endpoint_times: true`` on **all three** ``particle``,
``particle_coords`` and ``particle_points`` parsers used in the schema.
This projects each collected-step endpoint according to
``x_nominal = x_physical - drift_direction * drift_velocity_mm_us * t_ns / 1000``.
The stored reference tick is already removed by the hit-coordinate transform.
Each endpoint selects its drift volume from its original x coordinate;
missing times, positions outside all volumes and ambiguous shared boundaries
produce NaN positions and no PPN target. Invalid drift metadata raises an error.
Creation/destruction positions, ancestry vertices, kinematic times, input hits
and the source tables remain unchanged. The projected collected-step fields
also supply the constructed fragment and particle display endpoints.

This option is off by default pending an upstream coordinate convention.
It does not correct waveform response tails or guarantee physical alignment
from finite losses alone. Unavailable endpoints remain NaN.
Head-fragment rows can contain instance
endpoints rather than separate fragment endpoints, as documented by PIMM.

Synthetic tests cover alignment, charge conservation, ignored labels, empty
clouds, missing endpoints, event selection, worker serialization, batching and
truth HDF5 round trips. Optional production checks use campaign ``data``
directories via ``SPINE_PIMM_ROOT`` and assert nonzero supervision and gradients
for segmentation, PPN, Graph-SPICE and shower/track/interaction GrapPA. These
training smoke tests enable the endpoint projection consistently. Their
availability is not a claim that every objective has eligible targets in every
production.

.. code-block:: bash

   PYTHONPATH=src pytest -q test/test_io/test_pimm
   SPINE_PIMM_ROOT=/path/to/campaign/data PYTHONPATH=src \
     pytest -q -s test/test_io/test_pimm

.. autosummary::
   :toctree: generated

   parse.pimm.PIMMTensorParser
   parse.pimm.PIMMSegmentationParser
   parse.pimm.PIMMClusterLabelParser
   parse.pimm.PIMMParticleParser
   parse.pimm.PIMMParticlePointsParser
   parse.pimm.PIMMParticleCoordsParser
   parse.pimm.PIMMParticleGraphParser
   parse.pimm.PIMMMetaParser
   parse.pimm.PIMMEventInfoParser
   dataset.pimm
   read.pimm
   parse.pimm.base
   parse.pimm.cluster
   parse.pimm.metadata
   parse.pimm.particle
   parse.pimm.tensor

Entry Filtering
---------------

File-aware filtering is performed before ordinary reader selection. The
generic scan and manifest APIs delegate physical inspection to a backend such
as :class:`filter.LArCVEntryInspector`,
:class:`filter.HDF5EntryInspector` or
:class:`filter.CacheEntryInspector`.

.. autosummary::
   :toctree: generated

   filter.EntryInspector
   filter.hdf5.HDF5EntryInspector
   filter.hdf5.CacheEntryInspector
   filter.LArCVEntryInspector
   filter.scan_sources
   filter.build_manifest
   filter.load_entry_filter
   filter.eligible_entries_from_manifest
   filter.eligible_cache_entries_from_manifest

File Writers
------------

.. autosummary::
   :toctree: generated

   write.HDF5Writer
   write.CacheWriter

Tabular metric logs are written by :class:`spine.logging.CSVLogger`, not by
the generic event-output writer interface.

HDF5 format versions
--------------------

Flat SPINE HDF5 files are self-describing. The ``/info`` attributes separate
the producing software release from the physical file layout:

- ``spine_version`` identifies the SPINE release which produced the file.
- ``format`` is ``spine_hdf5`` for flat event files.
- ``format_version`` is ``1`` for the legacy region-reference/VLEN layout or
  ``2`` for the offset-based layout.

Files written before explicit layout versioning have no ``format_version`` and
are treated as version 1. :class:`read.HDF5Reader` detects both layouts
automatically. Select version 2 for new output explicitly during its rollout:

.. code-block:: yaml

   writer:
     provider: hdf5
     format_version: 2

Version 2 keeps derived scalar and fixed-width properties directly available
in each product's ``fixed`` compound dataset. Variable-length properties use
dtype-specific pools under ``variables``. Each pool declares its ordered field
names in the ``fields`` attribute and has one flat ``values`` dataset. The
corresponding integer offset row is stored directly in the object's ``fixed``
record. Product ``event_offsets`` map event ``i`` to rows
``event_offsets[i]:event_offsets[i + 1]`` without HDF5 region references.
Appending data with a different format version is rejected.

For high-level workflows which need only scalar and fixed-width object
attributes, the V2 reader can skip all variable-value pools:

.. code-block:: yaml

   dataset:
     provider: hdf5
     fixed_only: true

Full loading remains the default. ``fixed_only`` is intentionally restricted
to format version 2 files and omits variable attributes such as indexes,
matches, strings, and variable-width vectors. When classes are rebuilt, those
attributes retain their class defaults, so derived properties which depend on
them must not be used. Set ``build_classes: false`` to retain the stored
derived fields directly in the returned object dictionaries.

Analysis-only workflows may instead request projected multi-event chunks:

.. code-block:: yaml

   io:
     reader:
       provider: hdf5
       file_keys: output.h5
       columnar: true
       chunk_size: 1024

Columnar mode is a reader-wide policy. The analysis manager supplies the union
of fields requested by its scripts, and the reader returns flattened object
columns with an ``event_offsets`` boundary vector for each product. Version 2
uses its native offsets and fixed compound rows; version 1 projects the legacy
compound dataset through event region references. Legacy files must already
contain every requested scalar field, such as ``best_match_id``.

The driver currently restricts columnar mode to analysis-only configurations:
all configured scripts must implement ``process_columnar``, and model,
construction, post-processing, and ordinary output-writer blocks are rejected.

Legacy files may omit a field whose interpretation is known from provenance.
Use ``object_defaults`` to supply that field without overwriting values in
newer files which store it explicitly. For example, force missing neutrino
interaction schemes to LArSoft as follows:

.. code-block:: yaml

   io:
     reader:
       provider: hdf5
       file_keys: legacy_output.h5
       object_defaults:
         Neutrino:
           interaction_scheme: larsoft

The same option belongs under ``io.loader.dataset`` when an HDF5 dataset is
used through a data loader. Defaults are restricted to fixed-width scalar data
class fields and apply only when the field is absent from the stored schema;
they do not reinterpret an explicitly stored sentinel value.

The LArCV neutrino parser accepts ``larsoft``, ``genie``, ``gibuu``, ``nuwro``,
and ``neut`` for ``interaction_scheme``. The selected scheme controls how
``interaction_mode`` and ``interaction_type`` are resolved to named enum
members; it does not translate codes between generators. For the alternative
generators, modes use normalized GENIE scattering categories for convenient
cross-generator comparisons. GiBUU and NEUT interaction types use the process
IDs published in their NuHepMC metadata, while NuWro types use the simplified
NEUT-style channel ID written by ``nuwro2rootracker``.

Datasets
--------

The dataset layer bridges low-level readers and parser logic into map-style
event sources. A dataset can be nested below ``io.loader`` when a model needs
batched and collated products, or selected directly as ``io.dataset`` for
event-level construction, post-processing, analysis, and writing.

Direct dataset traversal does not require PyTorch and does not collate or
unwrap its products. For example, a LArCV-to-HDF5 conversion can reuse the
same parser schema as a loader-backed configuration:

.. code-block:: yaml

   base:
     iterations: -1

   io:
     dataset:
       provider: larcv
       file_keys: /path/to/input.root
       schema:
         particles:
           provider: particle
           particle_event: particle_pcluster
           cluster_event: cluster3d_pcluster
         meta:
           provider: meta
           sparse_event: sparse3d_pcluster
     writer:
       provider: hdf5
       file_name: /path/to/output.h5

   build:
     mode: truth
     units: cm
     fragments: true
     particles: true
     interactions: true

Exactly one of ``io.reader``, ``io.dataset``, or ``io.loader`` must be
configured. A direct ``JointDataset`` uses deterministic sequential pairing:
the primary source defines the traversal length and primary entry ``i`` is
overlaid with secondary entry ``i % len(secondary)``. Loader-backed joint
datasets retain their configured random, probabilistic, or sequential sampler
behavior.

SPINE cache repositories have their own dataset type and can also be paired
with raw input through the mixed dataset.

.. autosummary::
   :toctree: generated

   dataset.LArCVDataset
   dataset.CacheDataset
   dataset.HDF5Dataset
   dataset.PIMMDataset
   dataset.MixedDataset
   dataset.JointDataset

Sharded cache repositories
--------------------------

SPINE's production cache is a directory, conventionally named
``train.spine-cache``, containing an atomic ``manifest.json`` and immutable
HDF5 V2 shards. Each source and processing-stage generation owns one shard.
Publishing a later stage writes only that stage and atomically replaces the
small manifest; it never recopies earlier cache products. Readers snapshot the
manifest at initialization. Adding new downstream stages does not disturb an
active reader, but replacing stages while jobs are reading the same repository
is intentionally unsupported.

Create the first stage with an explicit repository path:

.. code-block:: yaml

   base:
     unwrap: true

   io:
     writer:
       provider: cache
       path: /path/to/train.spine-cache
       stage: deghosting
       keys: [data_adapt, seg_pred, orig_index]

A later cache-backed job can omit the writer path. The I/O manager discovers
the input repository and publishes the new stage back to it:

.. code-block:: yaml

   base:
     unwrap: true

   io:
     loader:
       minibatch_size: 64
       num_workers: 4
       dataset:
         provider: cache
         path: /path/to/train.spine-cache
         stage: deghosting
     writer:
       provider: cache
       stage: fragmentation

Mixed raw/cache training remains a normal mixed dataset. The child roles are
explicit: ``primary`` selects the authoritative dataset implementation, while
``cache`` is a manifest-backed SPINE cache. Storage-format aliases such as
``larcv`` and ``hdf5`` are intentionally not part of the mixed-dataset
contract:

.. code-block:: yaml

   dataset:
     provider: mixed
     primary:
       provider: larcv
       file_keys: /path/to/raw/*.root
       schema: {...}
     cache:
       path: /path/to/train.spine-cache
       stage: deghosting

When a scheduler-array task opens only a subset of the primary source files,
the mixed dataset automatically projects the complete repository onto matching
source identities in primary-file order. Cache shards belonging to other tasks
are not opened and do not participate in cardinality checks.

Set ``overwrite_stage: true`` to publish a replacement generation. The new
manifest is committed first; SPINE then removes the replaced generation and
every transitive descendant derived from it. A failed write or publication
therefore leaves the previously published cache untouched, while a successful
pipeline does not accumulate obsolete cache payloads. The manifest records the
exact upstream stage generations consumed by each new stage.

Hard process termination may leave unpublished transaction directories or
other unreachable generations. They can be inspected and removed explicitly::

   spine-cache gc /path/to/train.spine-cache --dry-run
   spine-cache gc /path/to/train.spine-cache

Garbage collection never removes files referenced by the current manifest and
defaults to a one-day minimum inactivity age. Active writers refresh a pending
transaction heartbeat, protecting both their pending data and shards being
moved into publication. This command is recovery maintenance, not a required
step in a successful production pipeline.

Scheduler arrays may build one repository without a final HDF5 merge by
setting ``parallel: true`` on every cache writer. Each task publishes a
disjoint set of source shards under the manifest lock. The first stage grows
the source roster as contributions arrive. For subsequent stages, the
manifest records the stage as incomplete—and readers reject it—until shards
for the complete established source roster have arrived::

   io:
     writer:
       provider: cache
       path: /path/to/train.spine-cache
       stage: deghosting
       parallel: true
       expected_sources: 400

Every task in one submission attempt must also receive the same
``SPINE_CACHE_PUBLICATION_ID`` environment variable. The orchestration layer
should generate a fresh UUID for each cache-stage submission and propagate it
to every array task and scheduler chunk. This attempt identity is intentionally
separate from experiment YAML and prevents shards from different retries or
configurations from being combined.

Before submitting those workers, register the attempt atomically::

   spine-cache begin /path/to/train.spine-cache deghosting \
     --publication-id 4c277...

Omitting ``--publication-id`` generates one and prints it for the launcher to
capture. Registration is the publication fence: workers may contribute only
under the currently registered ID. Beginning a newer attempt retires an older
incomplete candidate before any new worker starts, so delayed tasks from the
old attempt are rejected rather than allowed to reclaim the stage.

``expected_sources`` is the total number of source files with accepted entries
across all array tasks. A source rejected completely by an entry filter does
not need an empty shard and is not included in this count. The field provides
the completion barrier without a merge job and ensures a missing task cannot
leave a partial first stage looking valid. Parallel contributions must expose
identical product schemas and lineage. During initial construction, their
source sets must be disjoint.

Parallel replacement combines ``parallel: true`` with
``overwrite_stage: true``. Contributions are recorded as a hidden replacement
while readers continue seeing the old complete stage. Repeating a source
replaces that source's hidden contribution, which makes individual array tasks
safe to retry within one publication ID. The first contribution carrying a new
publication ID discards an incomplete candidate left by an older attempt. When
the final expected source arrives, the manifest atomically activates the
assembled replacement and invalidates the old stage plus all of its
descendants. No merge or finalization job is required.

The ordinary CLI path options understand this cache contract. For example,
``--output train.spine-cache`` overrides a cache writer's ``path``, while
``--source train.spine-cache`` and ``--val-source train-val.spine-cache``
override a cache dataset's ``path``. A cache repository is a single logical
input, so ``--source-list`` and multiple direct paths are rejected. Canonical
mixed datasets use role-qualified values such as
``--source primary=raw.root cache=train.spine-cache``; the same contract
applies to ``--val-source``.

Data augmentation
-----------------

These classes are selected by ``name`` in a dataset's ``augment``
configuration.  Their class pages list the available transformation options.

.. autosummary::
   :toctree: generated

   augment.AugmentManager
   augment.CalibrationAugment
   augment.CropAugment
   augment.FlipAugment
   augment.JitterAugment
   augment.MaskAugment
   augment.ResponseAugment
   augment.RotateAugment
   augment.TranslateAugment

Calibration-aware response variation keeps the nominal detector description
separate from the distributions sampled during training.  For example, this
configuration maps nominal raw ADC response into a response with independently
varied lifetime and gain, then adds image-level noise::

   augment:
     calibration:
       features:
         data: 0
       sources: sources
       run_info: run_info
       nominal:
         gain:
           gain: 185.0
         lifetime:
           lifetime: 3000.0
           driftv: 0.16
       throws:
         gain:
           gain:
             distribution: normal
             sigma: 0.05
             relative: true
             scope: tpc
             clip: [0.8, 1.2]
         lifetime:
           lifetime:
             distribution: normal
             sigma: 0.10
             relative: true
             scope: image
             clip: [0.5, 1.5]
       noise:
         scale: 0.5
         scope: voxel

The default ``vary_response`` mode applies the nominal correction and then the
inverse thrown calibration.  ``calibrate`` and ``simulate`` are available for
inputs that should cross the calibration boundary directly.  Arbitrary signal
response functions require an explicit ``inverse_response_func`` whenever an
inverse mode is used; stochastic noise is applied only after deterministic
response transformations.

Parsers
-------

Parsers translate raw reader outputs into framework-neutral parser products.
The HDF5 parser layer includes generic tensor, index, and object parsers for
cached data products.

The parser classes below are the values accepted by dataset ``schema``
entries.  Their constructor signatures are the schema's configurable
parameters.

.. autosummary::
   :toctree: generated

   parse.hdf5.tensor.HDF5TensorParser
   parse.hdf5.tensor.HDF5ClusterTensorParser
   parse.hdf5.tensor.HDF5FeatureTensorParser
   parse.hdf5.index.HDF5IndexParser
   parse.hdf5.index.HDF5IndexListParser
   parse.hdf5.index.HDF5EdgeIndexParser
   parse.hdf5.object.HDF5ObjectParser
   parse.hdf5.object.HDF5ObjectListParser
   parse.hdf5.cluster.HDF5ClusterLabelParser
   parse.larcv.misc.LArCVMetaParser
   parse.larcv.misc.LArCVRunInfoParser
   parse.larcv.misc.LArCVFlashParser
   parse.larcv.misc.LArCVCRTHitParser
   parse.larcv.misc.LArCVTriggerParser
   parse.larcv.sparse.LArCVSparse2DParser
   parse.larcv.sparse.LArCVSparse3DParser
   parse.larcv.sparse.LArCVSparse3DAggregateParser
   parse.larcv.sparse.LArCVSparse3DChargeRescaledParser
   parse.larcv.sparse.LArCVSparse3DGhostParser
   parse.larcv.cluster.LArCVCluster2DParser
   parse.larcv.cluster.LArCVCluster3DParser
   parse.larcv.cluster.LArCVCluster3DAggregateParser
   parse.larcv.cluster.LArCVCluster3DChargeRescaledParser
   parse.larcv.particle.LArCVParticleParser
   parse.larcv.particle.LArCVNeutrinoParser
   parse.larcv.particle.LArCVParticlePointParser
   parse.larcv.particle.LArCVParticleCoordinateParser
   parse.larcv.particle.LArCVVertexPointParser
   parse.larcv.particle.LArCVParticleGraphParser
   parse.larcv.particle.LArCVSingleParticlePIDParser
   parse.larcv.particle.LArCVSingleParticleEnergyParser

Parser implementation modules
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autosummary::
   :toctree: generated

   parse.base
   parse.clean_data
   parse.hdf5.tensor
   parse.hdf5.index
   parse.hdf5.object
   parse.hdf5.cluster
   parse.larcv.misc
   parse.larcv.sparse
   parse.larcv.cluster
   parse.larcv.particle

Data Pipeline Utilities
-----------------------

Tools for dataset preparation, augmentation, collation, and sampling.

.. autosummary::
   :toctree: generated

   collate
   sample
   augment
   overlay
   unwrap
   factories

Batch samplers
~~~~~~~~~~~~~~

.. autosummary::
   :toctree: generated

   sample.SequentialBatchSampler
   sample.RandomSequenceBatchSampler
   sample.BootstrapBatchSampler
   sample.JointSequentialBatchSampler
   sample.JointRandomSequenceBatchSampler
   sample.JointBootstrapBatchSampler
   sample.DistributedProxySampler
   collate.CollateAll

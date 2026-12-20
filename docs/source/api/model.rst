Model Module
============

The ``spine.model`` module contains the deep learning architectures used by SPINE for semantic segmentation, clustering, endpoint finding, graph construction, and end-to-end reconstruction tasks.

.. currentmodule:: spine.model

.. automodule:: spine.model
   :no-members:

Module Index
------------

The model package is built around configuration-driven instantiation through :class:`spine.model.ModelManager`. It includes convolutional, graph-based, and hybrid architectures tailored to sparse detector reconstruction rather than generic ML utilities.

.. autosummary::
   :toctree: generated

   ModelManager
   ValidationManager

Top-level model configurations
------------------------------

The ``model.provider`` setting selects one of the registered network/loss pairs
below.  Their class pages expose the model-specific configuration dictionaries
and output contracts.

.. autosummary::
   :toctree: generated

   full_chain.FullChain
   full_chain.FullChainLoss
   graph_spice.GraphSPICE
   graph_spice.GraphSPICELoss
   grappa.GrapPA
   grappa.GrapPALoss
   image.ImageModel
   image.ImageLoss
   spice.SPICE
   spice.SPICELoss
   uresnet.UResNetSegmentation
   uresnet.SegmentationLoss
   uresnet.BayesianUResNet
   uresnet.BayesianSegmentationLoss

The :doc:`uresnet_ppn` page documents the registered ``uresnet_ppn`` network
and loss without importing them during the documentation build. The
:doc:`optional_runtime` page covers the full-chain segmentation provider and
AdaBound optimizers, which have the same runtime constraint.

.. toctree::
   :hidden:

   uresnet_ppn
   optional_runtime

Implementation modules
----------------------

.. autosummary::
   :toctree: generated

   manager
   validation
   checkpoint
   factories
   uresnet
   uresnet.bayes
   spice
   full_chain
   image
   grappa
   graph_spice
   cnn
   common
   sparse

The point-proposal implementation is available as
``spine.model.uresnet.ppn``. Its API is imported only in a model-capable
runtime because the package defines PyTorch type aliases and modules at import
time.

Multi-task loss balancing
-------------------------

Composite objectives may select ``sum`` (the backward-compatible default),
``fixed`` or learned ``uncertainty`` balancing through a sibling module block.
Loss producers declare objective families and batch activity internally; user
configuration contains only the policy and optional scientific priorities.

For standalone GrapPA, weight names match its prediction heads, such as
``node_type`` or ``edge``. Compound vertex prediction exposes distinct
``node_vertex_primary`` and ``node_vertex_reg`` objectives::

   model:
     provider: grappa
     modules:
       grappa: ...
       grappa_loss: ...
       loss_balancing:
         provider: uncertainty

For ``full_chain``, a top-level policy balances complete provider stages. The
weight names are the stage names from the normalized chain plan. These stage
objectives are marked as composite in code, so users do not assign a fictitious
classification or regression family to a mixed reconstruction stage::

   model:
     provider: full_chain
     modules:
       chain: ...
       loss_balancing:
         provider: fixed
         weights:
           segmentation: 1.0
           particle_aggregation: 0.5

A policy inside a native stage loss block instead balances that stage's leaf
objectives. Chain-wide and nested fixed priorities may be composed, but two
levels of learned uncertainty balancing are rejected because their scales are
not independently identifiable.

Gradient monitoring
-------------------

Training can collect post-backward gradient diagnostics without changing the
optimizer update. Tracking is disabled by default. When enabled, the global
group covers every trainable network and loss-module parameter. Optional named
groups select canonical parameter names with shell-style glob patterns::

   train:
     optimizer:
       provider: Adam
       lr: 0.001
     gradient_tracking:
       interval: 100
       groups:
         backbone:
           - "network.uresnet.*"
         proposal:
           - "network.ppn.*"
         loss_balancer:
           - "loss.*log_variances.*"

Names begin with ``network.`` or ``loss.`` and are resolved after configured
parameter freezing but before distributed wrappers are installed. By default, each sampled
group reports its L2 norm, RMS value, maximum absolute value, missing-gradient
fraction and non-finite element count through the normal CSV and TensorBoard
backends. ``interval`` follows completed optimizer updates: an interval of 100
samples at zero-based iterations 99, 199 and so on. Rows between samples retain
the fixed CSV schema with ``gradient_sampled=0`` and ``NaN`` statistics.

Set ``include_global: false`` when only explicit groups are desired. Group names
must contain letters, numbers and underscores and must match at least one
trainable parameter, allowing misspelled or stale selections to fail during
model construction rather than silently producing empty diagnostics.

Automatic gradient groups
^^^^^^^^^^^^^^^^^^^^^^^^^

Use ``auto_groups`` to compare a module trained in isolation with the same
module in a full chain. For example, to log the L2 norm of every trainable
GrapPA shower parameter and the combined shower norm, use::

   train:
     gradient_tracking:
       include_global: false
       metrics: [norm]
       groups:
         shower: "network.grappa_shower.*"
       auto_groups:
         - prefix: network.grappa_shower

For a standalone run, change the glob to ``"network.*"`` and the prefix to
``network``. Both runs report ``gradient_shower_norm`` and use the same local
parameter names. For example, ``node_encoder.layer1.weight`` produces
``gradient_auto_node_encoder_layer1_weight_norm``.

The prefix matches a literal module path. Set ``depth: 1`` alongside ``prefix``
to combine all parameters under each immediate child, or ``depth: 2`` to keep
two path components. Omit ``depth`` for one group per parameter. Set ``name``
to replace the default ``auto`` label when tracking multiple modules.
Punctuation in local paths becomes underscores. Unmatched prefixes and
duplicate group names raise errors during initialization.

The optional ``metrics`` list applies to all groups. Choose any non-empty
subset of ``norm``, ``rms``, ``abs_max``, ``missing_fraction`` and
``nonfinite_count``. The sampling indicator is always logged.

UResNet boundary normalization
------------------------------

The following UResNet configuration fragment gives the input projection
its own BatchNorm momentum and uses the internal normalization settings
for the output::

   uresnet:
     norm_layer:
       provider: batch_norm
       momentum: 0.01
     input_norm:
       provider: batch_norm
       momentum: 0.1
     output_norm: true

Each option accepts a provider name, a provider mapping, or ``true`` to
create an independent layer from ``norm_layer``. Omit either option or set
it to ``false`` or ``null`` to keep the corresponding legacy behavior.
Use the same settings for training and inference with a given checkpoint.

* ``input_norm`` normalizes the initial convolution output before the first
  residual split. Both branches receive the normalized features. The first
  update skips its usual first normalization and retains its activation.
  This can help when large input charges dominate the shortcut.
* ``output_norm`` normalizes the last decoder feature plane. This can
  stabilize the scale of bilinear Graph-SPICE edge scores. The UResNet
  segmentation head skips its own normalization when this option is enabled,
  preserving a single normalization before the activation. The deepest
  encoder tensor and intermediate decoder planes are unchanged by this option.

Sparse CNN lattice phase
------------------------

UResNet-based backbones can randomize their alignment with strided sparse
convolutions during training without moving detector coordinates or labels::

   uresnet:
     lattice:
       period: auto

One phase is sampled independently for each sparse image. The phase affects
only the backend coordinate map and is disabled automatically in evaluation
mode. Coordinate-convolution features, GraphSPICE and SPICE embeddings, and
published PPN or vertex coordinates remain in the input coordinate frame.
The automatic period follows the encoder depth and covers every alignment of
its deepest convolution lattice. An explicit integer or per-axis sequence may
be supplied instead when a study requires a fixed phase range.

GrapPA group-restricted graphs
------------------------------

Use ``graph.group_by`` to restrict message-passing edges to nodes with the
same ancestor or particle-group label, while preserving the input nodes:

.. code-block:: yaml

   model:
     modules:
       grappa:
         nodes:
           source: group
         graph:
           provider: complete
           group_by: ancestor

Use ``group_by: group`` for particle groups, or another named cluster-label
field. The majority voxel label within each node supplies its group ID.
Structured cluster labels are required; full-chain graph preparation uses
``clust_label``. Explicit node-aligned ``groups`` passed to GrapPA override
the configured field, allowing upstream predicted assignments instead.

The restriction applies in both training and evaluation, after graph
generation and length cuts, and before edge encoding. A complete graph with
no length cut becomes a disjoint complete graph per group. Sparse graphs are
filtered, not rebuilt independently within each group. Equal negative IDs
also count as the same group, so unresolved labels should be handled upstream.
PID outputs remain per input node; ``nodes.source: ancestor`` would instead
change the node membership itself.

Supplied or cached ``edge_index`` products are used as-is: materialize the
cache with this setting enabled, or supply already restricted edges.

GrapPA edge safety ceiling
--------------------------

GrapPA can remove the complete edge set of any graph entry which exceeds a
configured safety ceiling. The limit is applied after graph construction or
cache loading and before edge encoding, so it protects both live and
materialized execution:

.. code-block:: yaml

   model:
     modules:
       grappa:
         max_edge_count: 1600000

The boundary is inclusive: an entry with exactly ``max_edge_count`` edges is
retained, while an entry above it keeps its nodes and node objectives but has
all edges removed. GrapPA emits an original-axis ``edge_keep`` mask so cached
edge targets and validity masks remain aligned. The mask is composed with any
later training-only edge or node dropout. The former ``graph.max_count``
setting remains accepted for compatibility but is deprecated and routed
through this common path.

GrapPA graph augmentation
-------------------------

Graph augmentations are configured inside the GrapPA model and applied only
while the module is in training mode. Undirected edge dropout preserves the
adjacent reciprocal-edge convention used by SPINE graphs.

.. autosummary::
   :toctree: generated

   grappa.augment.EdgeDropout
   grappa.augment.EdgeSelection

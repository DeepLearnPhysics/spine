# Full-chain configuration

The full chain is an ordered list of providers. Each provider consumes and
publishes named reconstruction products; the orchestrator does not contain a
hard-coded model order.

## Maintained configurations

The directory contains three related entry points:

- `full_chain_train.yaml` is the canonical end-to-end training example;
- `full_chain_test.yaml` is the canonical model-only inference/evaluation
  example;
- `full_chain_regression.yaml` is the checkpoint-pinned integration job used
  to validate model, reconstruction, and post-processing output together.

The train and test examples inherit the common model definition from the
regression configuration, but remove builders, post-processors, the writer,
and post-only input products. Their resolved configurations therefore contain
only `base`, `io`, and `model` sections while avoiding three independent copies
of the full model definition.

Each provider adapter declares four parts of its contract:

- `requires`: canonical products that must already exist;
- `optional`: canonical products used when available;
- `provides`: canonical products made available to later stages;
- `replaces`: existing products that it may intentionally supersede.

The plan is dependency-checked at construction time, and required inputs are
checked again at execution time. Public model outputs are kept separate from
canonical inter-stage products, so adding a diagnostic output cannot silently
change downstream reconstruction.

```yaml
model:
  provider: full_chain
  modules:
    chain:
      stages:
      - name: segmentation
        provider: segmentation
        uses: uresnet_ppn
        loss: uresnet_ppn_loss
        config:
          mode: uresnet
          point_proposal: ppn
      - name: fragmentation
        provider: fragmentation
        uses: graph_spice
        loss: graph_spice_loss
        config:
          mode: graph_spice
```

## Deghosted charge diagnostics

Reconstructed charge redistribution can optionally retain its per-voxel
inputs. Enable `store_charge_info` on the deghost provider together with
`average` or `collection` charge rescaling:

```yaml
      - name: deghosting
        provider: deghost
        config:
          mode: uresnet
          charge_rescaling: average
          store_charge_info: true
```

This publishes `charge_per_plane` and `charge_multiplicity`, each with three
columns and the same post-deghost row partition as `data_adapt`. Together they
record the plane charge and number of retained space points sharing each hit,
so the redistributed contribution from an active plane is
`charge_per_plane / charge_multiplicity`. These potentially large diagnostics
are absent by default. In the historical mode-matrix schema,
`store_charge_info` belongs beside `charge_rescaling` in `modules.chain`.

`uses` lists sibling module blocks injected into the provider configuration.
`loss` is either one sibling loss block or a mapping of provider-owned task
names to blocks. The historical `chain` mode matrix remains accepted and is
translated into this representation during construction.

## Calibration placement

In the ordered schema, calibration is an ordinary provider. Its position in
the `stages` list determines when it runs, so its configuration does not need
a `stage` option:

```yaml
    chain:
      stages:
      - name: calibration
        provider: calibration
        uses: calibration
        config:
          mode: apply
      - name: segmentation
        provider: segmentation
        uses: uresnet_ppn
        config:
          mode: uresnet
```

The historical mode-matrix schema is unordered. For that schema only,
`modules.calibration.stage` remains required so the compatibility translator
knows which generated stage calibration must precede. The translator consumes
that option; it is not part of the calibration provider interface.

## GrapPA graph materialization

Cache jobs can stop at GrapPA's deterministic graph boundary instead of
running message passing, prediction heads, grouping, and object construction.
Fragment-node materialization supports the shower, track, and joint-particle
paths:

```yaml
    chain:
      stages:
      - name: fragmentation
        provider: fragmentation
        uses: graph_spice
        config:
          mode: graph_spice
      - name: fragment_graph
        provider: fragment_graph
        uses: [grappa_shower, grappa_track]
        loss:
          shower: grappa_shower_loss
          track: grappa_track_loss
```

The stage intrinsically publishes each path's edge index, node and edge
features, and configured static target/validity pairs. GrapPA checkpoints and
the historical ``return_features`` and ``return_targets`` overrides are not
needed. If grouped or class-selected GrapPA node dropout is configured, the
stage also materializes its truth-derived group IDs and eligibility mask from
``clust_label``. Cached training then samples a fresh dropout selection on
every iteration. Public graph products consistently use the stage-first
namespace, such as ``fragment_graph_shower_edge_index`` and
``fragment_graph_shower_edge_target``. The upstream canonical products
``fragment_clusts`` and ``fragment_shapes`` retain their existing names.

Interaction GrapPA uses particles as graph nodes. A particle-node cache job
may either receive the canonical particle products as declared chain inputs or
run an upstream provider which constructs them:

```yaml
    chain:
      inputs: [particle_clusts, particle_shapes, particle_primaries]
      stages:
      - name: particle_graph
        provider: particle_graph
        uses: grappa_inter
        loss: grappa_inter_loss
```

Both providers cache only iteration-independent supervision. Dynamic forest
selection and predicted-group purity are rebuilt from the current network
outputs during cached training.

## Particle image tasks

An image encoder can classify or regress reconstructed particle clusters after
particle aggregation. It is independent of interaction GrapPA and can replace
individual GrapPA node heads while leaving interaction aggregation enabled.

```yaml
    chain:
      stages:
      # Segmentation, fragmentation and particle aggregation precede this.
      - name: particle_tasks
        provider: particle_image
        uses: image_particle
        loss: image_particle_loss
      - name: interaction_aggregation
        provider: interaction_aggregation
        uses: grappa_inter
        loss: grappa_inter_loss
        config:
          mode: grappa
          task_modes:
            type: image
            primary: image
            orient: grappa

    image_particle:
      objects:
        source: explicit
      encoder:
        provider: cnn
        num_input: 1
        spatial_size: 768
        filters: 32
        depth: 5
        reps: 2
      heads:
        pid: 5
        primary: 2

    image_particle_loss:
      pid:
        provider: class
        label: clust_label
        target: pid
        loss: ce
      primary:
        provider: class
        label: clust_label
        target: interaction_primary
        loss: ce
```

When an image provider owns a task, remove that task's named node loss from
`grappa_inter_loss`. The chain rejects duplicate GrapPA supervision during
construction because the corresponding GrapPA logits are intentionally not
published.

The `pid` image head is published as `particle_node_type_pred`, so existing
particle builders consume it exactly as they consume GrapPA's type prediction.
Likewise, `orientation` maps to `particle_node_orient_pred`. Arbitrary extra
heads such as energy regression are published as
`particle_node_<head>_pred`.

## Interaction vertexing

Interaction vertexing is a reduction stage after interaction aggregation. It
publishes one `interaction_vertices` row and one
`interaction_vertex_scores` value for every `interaction_clusts` entry. The
interaction builder consumes the vertex product when available and otherwise
retains its unset (`NaN`) vertex.

A vertex PPN supplies voxel-aligned proposals through the segmentation stage:

```yaml
    chain:
      stages:
      # Segmentation must use a uresnet_ppn block with a `vertex` head.
      - name: segmentation
        provider: segmentation
        uses: uresnet_ppn
        config:
          mode: uresnet
          point_proposal: ppn
      # Fragmentation and both aggregation stages precede this reducer.
      - name: interaction_vertexing
        provider: interaction_vertexing
        config:
          mode: ppn
          score_threshold: 0.5
          pool_radius: 1.999
          pool_score_fn: max
```

Interaction GrapPA can instead expose a named five-output vertex head: two
primary logits and three position values. The reducer chooses the particle
with the largest primary probability in each predicted interaction.

```yaml
    chain:
      stages:
      - name: interaction_aggregation
        provider: interaction_aggregation
        uses: grappa_inter
        loss: grappa_inter_loss
        config:
          mode: grappa
      - name: interaction_vertexing
        provider: interaction_vertexing
        config:
          mode: grappa
          normalize_positions: false
          use_anchor_points: false

    grappa_inter:
      gnn_model:
        node_pred:
          vertex: 5

    grappa_inter_loss:
      node_loss:
        vertex:
          provider: vertex
          normalize_positions: false
          use_anchor_points: false
```

Anchor mode additionally requires an endpoint-producing GrapPA node encoder,
such as the geometric encoder with `add_points: true`. The legacy schema uses
`chain.vertexing: ppn` or `chain.vertexing: grappa`; reducer options belong in
the sibling `interaction_vertexing` module block. When a learned vertex is
enabled, omit the geometric `post.vertex` processor unless intentionally
replacing the learned result.

External providers can be registered with `register_provider`, or referenced
as `package.module:PROVIDER_SPEC`. A provider may publish several capabilities
at once—for example, semantic predictions and fragments—without any change to
`FullChain`.

## Selecting voxels for detector variations

Set `selection` inside the `charge_variation` or `diffusion` stage config.
The same option is available under `augment.diffusion`.

| Selection | Input voxels eligible for the variation |
| --- | --- |
| `all` (default) | All input voxels |
| `truth` | Voxels matching a nonnegative particle index in the original compact cluster labels |
| `unassigned` | Voxels without such a match, including retained truth ghosts |

Both restricted modes require `clust_label` with particle information.
They use voxel coordinates before any label propagation. On overlays, a
truth association is only a proxy for simulated origin. A mixed input voxel
is treated as a whole because it carries a single reconstructed charge.

For example, to vary truth-associated charge and then broaden it, insert
these stages after deghosting and hit rescaling, before nominal calibration.
This example assumes the input charge is already in electrons.

```yaml
- name: charge_variation
  config:
    selection: truth
    use_labels: false
    calibration: {gain_applied: true}
    default: {scale: 1.01}
- name: diffusion
  config:
    selection: truth
    sigma: 0.07
```

Selection limits which charges change. The dQ/dx estimator still sees the
full neighborhood and `use_labels` controls its particle preference. A
proton override still requires `use_labels: true` and `seg_label`.

Diffusion keeps each excluded contribution at its original location with
unit weight. Only selected charge is diffused, thresholded and optionally
normalized. A background site can gain charge from a selected neighbor.
The combined charge determines the output and all contributions participate
in label assignment. Nominal calibration still covers the full image.

## Local charge variations before segmentation

Place the optional `charge_variation` provider immediately after deghosting
and hit charge rescaling, before any nominal calibration or segmentation.
It requires `meta` in the model inputs. Supply `sources` for TPC assignment
or the nearest TPC is used. Pass `run_info` for run-dependent corrections.
The stage uses its own `calibration` block only to estimate electrons.
Specify gain once or set `gain_applied: true` for input in electrons.
Lifetime and transparency corrections are optional. The provider multiplies
the original charge by the resulting scale, so subsequent stages still see
the input charge units. Existing nominal calibration stays in place.

With `use_labels: true`, also pass `seg_label` and `clust_label` with particle
information. The label adapter uses the retained original indices to propagate
unambiguous associations to residual ghosts. This temporary assignment leaves
the original truth available for semantic adaptation. Omit `use_labels` for
a purely geometric estimate without truth inputs.

The estimator uses a 0.52 cm radius by default. Within each TPC it sums
charge over same-particle neighbors and the central voxel, falling back to
all neighbors when the particle is unknown or has no neighbor. The length
is the span along the local PCA axis plus one mean voxel crossing length.
This assumes cubic voxels. Isolated points, tied leading axes, nonpositive
charge or density, and invalid recombination inversions keep their charge.

Each of `default` and `proton` accepts one of the following options.

- `recombination: {mbox_beta: 0.21}` overrides parameters of the
  `nominal` model. SPINE inverts the nominal response and takes the ratio
  of varied to nominal charge at the same energy loss and drift angle.
  Use `recombination: {}` for an identity check.
  Supported models are `birks`, `mbox` and `mbox_ell`.
- `response_func: "1 + 0.01 * (x > 80000)"` evaluates a multiplicative
  NumExpr function of local charge density in electrons/cm.
- `scale: 1.01` supplies a constant factor for resolved points.

Without a proton block, the default applies to all particle types. A proton
block requires labels and replaces the default for proton-labeled voxels.
Other voxels, including unknown PID, use the default. Omitting the default
leaves those voxels unchanged. Omit the stage to disable the variation.

## Spatial diffusion as a detector variation

Insert the following stage after deghosting and hit-charge rescaling, before
calibration and segmentation. Include `meta` in the network inputs and pass
`sources` when available. The numbers below are illustrative.

```yaml
- name: diffusion
  config:
    sigma: [0.1, 0.2, 0.2]
    truncate: 3.0
    threshold: 1.0
    normalize: false
    expand: true
```

The same kernel is available during training through the dataset's
`augment.diffusion` configuration. Use the full-chain stage for inference
on reconstructed charge. The stage consumes the first charge feature and
produces a charge-only image. Wire-hit associations and deghosting outputs
remain on the original image.

- `sigma` is the **additional** Gaussian standard deviation in cm, scalar or
  in image x, y, z order. The axes do not rotate with the drift field. Set a
  component to zero to disable it. For independent Gaussian broadening from
  width `a` to `b`, use `sqrt(b**2 - a**2)` for `b >= a`.
- Each source is centered on its voxel. The kernel integrates the Gaussian
  over each receiving voxel out to `truncate` standard deviations per axis.
  There is no spread along axes where this support stays inside one voxel.
  With `expand: false`, only occupied sites receive charge.
- Charge is normalized per input after clipping to the image and detector
  partitions. Initialized geometry restricts transfers to the same nearest
  TPC. When source IDs are supplied, a new site's largest kernel weight
  determines its source, with ties going to the first donor. Without either
  geometry or sources the image is treated as one volume.
- `threshold` removes sites below the specified input charge after summing
  contributions. Omit it for charge conservation. Check occupancy and
  charge loss when choosing a threshold. A wider kernel can substantially
  increase memory use and inference time.
- Set `normalize: true` to multiply all surviving charges by the input total
  divided by the retained total. This runs once per image (per module for
  split images), after the cut. It preserves the selected coordinates and
  total input charge. Individual tracks, local dQ/dx and calibrated energy
  can still change. If the cut removes all positive charge, normalization
  raises an error. Empty images remain valid.

The optional `seg_label`, `clust_label` and `energy_label` inputs are
transported for downstream stages. Original inputs remain available.
Outputs with the suffix `_diffused` hold the corresponding transported
truth before semantic adaptation. The strongest contributing particle
determines each site's label, using its strongest donor for the semantic
class. These labels describe the transformation, not independent truth.

The stage replaces the one-to-one `orig_index` mapping with `diffusion_map`.
Each event contains rows of (destination row, original input row, transfer
weight). The weights include any normalization and can exceed one.
For ghost-aware matching against original
truth, use coordinate matching (`use_orig_index: false` with metadata), or
match on adapted truth. Consumers that assume a simple row selection need
to account for the new voxel domain.

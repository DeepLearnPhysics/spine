# SPINE Configuration System

The SPINE configuration system provides advanced YAML configuration management with file composition, parameter overrides, and metadata-based version control.

## Table of Contents

- [Quick Start](#quick-start)
- [Core Features](#core-features)
- [File Composition](#file-composition)
- [Parameter Overrides](#parameter-overrides)
- [Removing Keys](#removing-keys)
- [Command Line](#command-line)
- [Metadata System](#metadata-system)
- [Configuration Types](#configuration-types)
- [Version Compatibility](#version-compatibility)
- [Modifier System](#modifier-system)
- [Complete Examples](#complete-examples)
- [API Reference](#api-reference)

## Quick Start

```python
from spine.config import apply_overrides, load_config_file

config = load_config_file('config.yaml')
config = apply_overrides(config, ['io.loader.batch_size=16', 'model.debug=true'])
```

```yaml
# config.yaml
__meta__:
  version: "260107"
  description: "My training configuration"

include: base_config.yaml

override:
  io.loader.batch_size: 16
  model.learning_rate: 0.001

model:
  provider: full_chain
  num_layers: 5
```

## Core Features

### File Composition with `include:`

Compose configurations from multiple files:

```yaml
# Single include
include: base_config.yaml

# Multiple includes (processed in order)
include:
  - base/base.yaml
  - io/io.yaml
  - model/model.yaml
  - post/post.yaml
```

**Inline includes** with `!include` tag:

```yaml
model:
  backbone: !include model/backbone.yaml
  head: !include model/head.yaml
```

**Path resolution** with `!path` tag:

```yaml
# Resolve file paths relative to config file without loading content
post:
  flash_match:
    cfg: !path flashmatch/config.yaml  # Resolved to absolute path

model:
  weights: !path ../weights/model.ckpt  # Resolved relative to this config
  
io:
  output: !path outputs/results.h5      # File must exist at load time
```

The `!path` tag is useful for:
- Post-processor configuration files
- Model weight paths  
- Data file references
- Any path that needs proper resolution but shouldn't be loaded as config

Unlike `!include`, `!path` returns the resolved absolute path as a string rather than loading the file content. The file must exist or an error is raised.

**Automatic file downloads** with `!download` tag:

```yaml
model:
  # Simple URL download
  weights: !download https://portal.nersc.gov/project/dune/weights/model.ckpt
  
  # With SHA256 hash validation (recommended)
  weights: !download
    url: https://portal.nersc.gov/project/dune/weights/model.ckpt
    hash: 8f4e7d3c2b1a9e6f5c4d3b2a1e9f8c7d6b5a4e3f2c1b0a9e8d7c6b5a4f3e2d1c
```

The `!download` tag automatically downloads and caches remote files:
- **Caching**: Files cached in `.cache/weights/` under `$SPINE_PROD_BASEDIR` or `$SPINE_BASEDIR`
- **Centralized**: Single cache location regardless of execution directory
- **Smart reuse**: Existing files with matching hash aren't re-downloaded
- **Hash validation**: Optional SHA256 verification ensures file integrity
- **Production ready**: Ideal for model weights and large reference files
- **Override**: Set `$SPINE_CACHE_DIR` to use a custom cache location

The run CLI resolves downloads after configuration composition and command-line
overrides (including `--weight-path`, `--module-weight`, and `--set`). Replaced
resources are not downloaded. This also applies to `--export-weights`. Direct
`load_config` / `load_config_file` calls retain eager downloads by default.

Benefits for production:
- Fully reproducible: exact weight URLs in version control
- No manual downloads: users run configs directly
- Cache efficient: download once, reuse everywhere
- Integrity verified: hash validation prevents corruption

#### Path Resolution

Both `!include` and `!path` tags use the same path resolution strategy. SPINE searches for files in this order:

1. **Absolute paths**: Used as-is if they exist
2. **Relative paths**: Resolved relative to the including config file
3. **SPINE_CONFIG_PATH**: Searches through directories specified in the `SPINE_CONFIG_PATH` environment variable

**Extension handling**: If a file isn't found, SPINE automatically tries adding `.yaml` or `.yml` extensions.

**Example with SPINE_CONFIG_PATH**:

```bash
# Set shared config directories
export SPINE_CONFIG_PATH="/usr/local/spine/configs:/home/user/shared_configs"

# Now configs can include files from these directories without absolute paths
```

```yaml
# config.yaml - can include files from SPINE_CONFIG_PATH
include:
  - base/default.yaml      # Found in /usr/local/spine/configs/base/default.yaml
  - detectors/icarus       # Auto-adds .yaml, finds in /home/user/shared_configs/detectors/icarus.yaml

post:
  flash_match:
    cfg: !path flashmatch/default.yaml  # Also searches SPINE_CONFIG_PATH
  
io:
  reader:
    batch_size: 32
```

**Multiple search paths**: Separate paths with `:` (like `PATH` or `PYTHONPATH`):

```bash
export SPINE_CONFIG_PATH="$HOME/.spine/configs:/opt/spine/configs:/shared/configs"
```

**Path precedence**: Relative paths (from the config's directory) always take precedence over `SPINE_CONFIG_PATH` entries. This allows local overrides of shared configs.

### Parameter Overrides with `override:`

Override specific parameters using dot notation:

```yaml
include: base_config.yaml

override:
  io.loader.batch_size: 16
  io.loader.num_workers: 8
  model.learning_rate: 0.001
  model.modules.uresnet.depth: 5
```

**List operations**:

```yaml
override:
  # Append to list
  parsers+: [meta, run_info]
  
  # Replace entire list
  parsers: [sparse3d, cluster3d]
```

### Ordered Named-List Edits with `~`

Use a `~` suffix under `override:` to edit an existing list of mappings by
their unique `name` fields. This works for reconstruction stages or any other
named list; no model-specific modifier handling is required.

```yaml
include: base_config.yaml

override:
  model.modules.chain.stages~:
    - insert:
        before: deghosting
        value:
          name: predeghost_scale
          provider: calibration
          config:
            mode: apply
            calibration:
              gain:
                gain: 1.1
    - update:
        name: predeghost_scale
        changes:
          config:
            calibration:
              gain:
                gain: 1.2
    - remove:
        name: obsolete_stage
```

The base configuration must contain the named anchors/targets used in the
example. Names match the entry's `name` exactly, not its provider or position.
A single edit mapping can be supplied instead of a list:

```yaml
override:
  model.modules.chain.stages~:
    insert:
      after: deghosting
      value:
        name: presegmentation_calibration
        provider: calibration
        config:
          mode: label
```

Supported operations:

- `insert`: Requires `value` and exactly one of `before` or `after`. Inserts
  immediately next to the named anchor; the new name must be unique.
- `update`: Requires `name` and `changes`. Recursively merges mapping fields,
  replacing other values (including lists). Unspecified fields are preserved.
  `null` is a literal value, not deletion. Changing `name` is prohibited.
- `remove`: Requires `name`. Removes exactly that named entry.

All entries in the target list must be mappings with unique nonempty string
names. Unknown operation fields, invalid types, duplicate names, missing paths,
and missing targets are errors, even with `strict: warn`. An edit sequence is
applied only if all its operations succeed. Neither its payloads nor the
previous list are mutated.

**Execution order:** Includes are processed in declared order. Each included
configuration is merged and its overrides applied before the next include.
The including file's own configuration is then merged and its overrides applied.
Within an `override:` mapping, directives execute in declaration order; within a
`path~:` list, edits execute in list order and can target earlier insertions.
For a self-contained A → B → C include chain, resolving B first and including
that result in C gives the same named-list result as loading C directly.

A standalone modifier may edit a list provided by an earlier sibling include.
Named edits never wait for a later include to provide a missing target, and a
later include that replaces the list replaces the earlier edit result too.
Repeated insertion after X puts each new item immediately after X: inserting
A, then B, produces `X, B, A`. Use A as the second anchor for `X, A, B`.

Existing `+` (append), `-` (remove by value or dictionary key), and top-level
`remove:` (delete a configuration path) retain their semantics. In particular,
`path-: [some_name]` does not remove a mapping whose `name` is `some_name`.

The same `~` operation is available to CLI overrides, which run after file
configuration loading:

```bash
spine -c config.yaml --set 'model.modules.chain.stages~=[{remove: {name: obsolete_stage}}]'
```

### Ordered Module Configurations

Managers that execute a configurable sequence of modules share the same
`stages:` structure:

```yaml
stages:
  - name: implementation
    option: value
  - name: second_instance
    provider: implementation
    option: another_value
```

`name` is required and identifies the instance; `provider` selects its
implementation and defaults to `name` when omitted. An explicitly null, empty,
or whitespace-only provider is invalid. Provider-only entries are not accepted.
The shared parser normalizes this structure and legacy module mappings into
one representation, separating instance identity from provider identity.

- List order is execution order; stage-level `priority` is rejected.
- Instance names must be unique, nonempty strings. Providers may repeat.
- Provider parameters may be inline (as above) or nested in an explicit
  `config:` mapping. Mixing both forms within an entry is rejected, even when
  the keys do not overlap or `config` is empty. Null `config` is invalid.
- Structural fields (`name`, `provider`, `config`, and stage-level `priority`)
  are reserved. Other inline fields are forwarded to the provider, which
  validates its parameter names. Nested keys remain provider configuration;
  individual provider factories may reserve additional keys of their own.
- Legacy module mappings remain supported with each manager's existing ordering
  policy. They cannot be mixed with `stages:` in the same manager configuration.
- Manager-level settings remain outside the list. The manager removes these
  settings before passing the module configuration to the shared parser.
- Dependency rules, whether an empty sequence is meaningful, and execution
  details belong to the consuming manager; the parser never rearranges stages.

The shared format is supported by analysis (`ana.stages`), post-processing
(`post.stages`), calibration, and data augmentation. Calibration and augmentation
paths depend on their owning component. FullChain already uses an ordered
`chain.stages` schema with additional model-specific fields.

The nested alternative is equivalent:

```yaml
stages:
  - name: implementation
    config:
      option: value
```

FullChain follows the same rule: inline parameters and `config` cannot be mixed.
Its structural `uses` and `loss` fields may accompany either parameter form.
All ordered stage lists reject stage-level `priority`; legacy mapping-based
scheduling retains each manager's existing priority behavior.

### Implementation selectors

Use `provider` to select an implementation for factory components (readers,
writers, datasets, samplers, parsers, model utilities) and the top-level model:

```yaml
io:
  reader:
    provider: hdf5
    file_keys: input.h5
  writer:
    provider: hdf5
    config:
      file_name: output.h5
```

Legacy implementation selectors `name`, `parser`, and `collate_fn` remain
accepted in their existing contexts with a `DeprecationWarning`. Migrate them
to `provider`; specifying multiple selectors is an error, even if their values
agree. Scalar provider shorthand remains supported by generic factories.

In ordered lists, `name` is the **instance identity**, not a deprecated selector;
omitting `provider` defaults it to `name`. In legacy module mappings, the mapping
key identifies the instance and supplies the default provider. An I/O schema key
instead identifies an **output product**, so each parser descriptor must select
its implementation explicitly. Metadata names and geometry detector names are
not implementation selectors and are unchanged.

Factories share `resolve_module_provider` for selector validation and
`extract_module_parameters` for parameter extraction. Code that inspects a
provider before construction uses the same resolver, without repeating the
deprecation warning emitted at construction.

Generic factory consumers, including I/O parsers, accept inline parameters or
`config` with the same no-mixing rule. The old YAML `args` and `kwargs` wrappers
are no longer supported and raise an error directing users to `config`.
Constructor invocation is keyword-only. Runtime-injected Python keyword
arguments remain supported, but collisions with configured parameters fail.
I/O schemas remain output-product mappings, not ordered stage lists.

```yaml
schema:
  data:
    provider: sparse3d
    config:
      sparse_event: sparse3d_data
```

When migrating, move keyword entries from `kwargs` or mapping-valued `args` to
`config`. Convert positional `args` to named parameters. If an entry mixes inline
and nested parameters, consolidate all provider parameters into one form;
there is no implicit precedence.

For example, analysis settings can accompany its module list:

```yaml
ana:
  overwrite: true
  prefix_output: true
  stages:
    - name: my_analysis
      provider: analysis_provider
      config: {}
```

The provider in this schematic example must be replaced with a registered
implementation. Any supported stage list can be edited with `path~:` modifiers.
When migrating a legacy mapping, retain its resolved execution order (including
priority ties where applicable), move each mapping key to instance `name`, move
its implementation `name` to `provider` (defaulting to the mapping key), and put
provider parameters inline or in `config` without scheduling metadata.

For new consumers, use `parse_module_config(..., stages_key="stages")` or
`instantiate_modules(..., stages_key="stages")` from `spine.config.factory`.
Ordered stages always retain list order. The existing priority options govern
legacy mappings only; `priority_key=None` leaves legacy provider fields untouched
for managers that do not interpret priority. Opt-in preserves compatibility with
mapping-only callers, including modules literally named `stages`.

### Null Values and Removing Keys

`null` is a value, not a deletion operation. Use `remove:` to delete paths:

```yaml
include: base_config.yaml

override:
  io.loader.num_workers: null   # Keep the key with a null value
  io.loader.batch_size: 16

remove:
  - io.loader.shuffle          # Delete the key
  - base.debug_mode
```

A single path may also be supplied as `remove: base.debug_mode`.
The same null-as-value rule applies to CLI assignments and named-list updates.

All loading boundaries use the same directive order: resolve includes in their
listed order, merge the file's own content, apply `override:` entries in
declaration order, then apply `remove:` paths. Placing the `remove:` block earlier
in the YAML does not change this order. Each included modifier finishes before
the next include is merged, so later files can restore an earlier removed key.
Missing targets follow the deferred-resolution and optional-path rules below.

This changes included files that previously relied on removals running first.
Remove redundant deletions of keys that an override replaces or already omits.
For example, overriding a batch size needs no preceding removal of that same
key; replacing an input mapping needs no removal of its former children.

### Command Line

CLI overrides support the same `+`, `-`, and `~` collection operators as YAML
`override:` directives, in addition to ordinary assignments. Quote expressions
so the shell does not interpret their syntax:

```bash
spine --config config.yaml --set 'parsers+=[meta, run_info]' --set 'parsers-=[obsolete]'
```

Override any parameter from command line:

```bash
# Single override
spine --config config.yaml --set io.batch_size=16

# Multiple overrides
spine --config config.yaml \
  --set io.batch_size=16 \
  --set model.learning_rate=0.001 \
  --set model.debug=true
```

## Metadata System

Add version control and compatibility checking via `__meta__` blocks:

```yaml
__meta__:
  # Identity
  version: "260107"              # YYMMDD format
  date: "2026-01-07"
  name: "my_config"
  description: "Clear description"
  tags: [production, latest]
  
  # Type and behavior
  kind: "bundle"                 # "bundle", "mod", or "fragment"
  strict: "error"                # "error" or "warn"
  list_append: "unique"          # "unique" or "append"
  
  # Compatibility
  compatible_with:
    base: "==260107"
    io: ">=260101"
  
  # Modifier fields
  priority: 10                   # Lower = applied first
  applies_to: [mc, data]
  requires: []
  conflicts_with: []
  
  # Model weights
  weights:
    path: /path/to/model.ckpt

# Actual configuration
base:
  world_size: 1
```

### Version Format

Versions must be **exactly 6 digits** in `YYMMDD` format:

- ✓ Valid: `"260107"`, `"240719"`
- ✗ Invalid: `"1.0.0"`, `"26.01.07"`, `"2026-01-07"`

### Metadata Fields

| Field | Type | Purpose |
|-------|------|---------|
| `version` | string | Config version (YYMMDD) |
| `date` | string | Creation date (ISO format) |
| `name` | string | Config/modifier name |
| `description` | string | Human-readable description |
| `tags` | list[str] | Categorization tags |
| `kind` | string | `"bundle"`, `"mod"`, or `"fragment"` |
| `strict` | string | `"error"` or `"warn"` |
| `optional_paths` | list[str] | Exact local directive paths allowed to be absent |
| `list_append` | string | `"append"` or `"unique"` |
| `compatible_with` | dict | Version requirements |
| `extends` | string | Modifier category |
| `priority` | int | Modifier application order |
| `applies_to` | list[str] | Data types (`mc`, `data`) |
| `requires` | list[str] | Required modifiers |
| `conflicts_with` | list[str] | Conflicting modifiers |
| `weights` | dict | Model weight paths |
| `components` | dict | Component versions |

## Configuration Types

### Bundles (`kind: "bundle"`)

Complete, standalone configurations that can be run directly:

```yaml
# icarus_production.yaml
__meta__:
  kind: "bundle"
  version: "260107"
  strict: "error"        # Fail on missing paths
  description: "Complete ICARUS production config"

include:
  - base/base.yaml
  - io/io.yaml
  - model/model.yaml
  - post/post.yaml

base:
  world_size: 1
  iterations: 1000
```

**Characteristics:**
- Self-contained and complete
- Run directly: `spine --config my_bundle.yaml`
- Default `strict: "error"` (fail on invalid overrides)
- Typically include full base configuration

### Modifiers (`kind: "mod"`)

Partial configurations designed to be included into bundles:

```yaml
# gpu_optimizations.yaml
__meta__:
  kind: "mod"
  version: "260107"
  strict: "warn"         # Warn on missing paths
  description: "GPU memory optimizations"
  priority: 20
  applies_to: [mc, data]

override:
  io.loader.batch_size: 64
  io.loader.num_workers: 16
  base.sparse_backend: spconv
  base.precision: fp16
```

**Characteristics:**
- Incomplete by itself
- Meant to be included: `include: my_mod.yaml`
- Default `strict: "warn"` (allow optional modifications)
- Contains overrides or specialized settings

### Fragments (`kind: "fragment"`)

Reusable, intentionally unversioned configuration pieces designed to be included
by versioned components:

```yaml
# io_common.yaml
__meta__:
  kind: "fragment"

io:
  loader:
    batch_size: 4
    num_workers: 8
```

**Characteristics:**
- Partial configuration shared by one or more versioned components
- May be included without triggering a missing metadata warning
- Does not contribute its own version to component compatibility tracking
- Propagates component versions from any nested includes
- Default `strict: "error"`

### Strict Mode

For missing collection targets and explicit path removals, the declaring
file's `strict` setting controls the outcome:

- `strict: error`: raise an exception.
- `strict: warn`: warn with the declaring file and target path, then skip.

These settings remain attached to deferred operations. An enclosing modifier
with `strict: warn` no longer weakens a fragment's `strict: error`.
Incomplete modifiers that previously loaded alone with warnings may now fail;
load them with their required base configuration.

For ordinary assignments with unresolved parent paths, compatibility is
temporarily preserved: skip with a `FutureWarning`, even under `strict: error`.
Silent skipping is deprecated; a future release will apply the declaring
strictness to these assignments too. A new leaf key is allowed when its parent
exists. Named-list edits always fail on missing paths or names.

### Deferred and optional operations

Reusable fragments may declare assignments or collection operations before
their enclosing configuration supplies the target. Pending operations retain
declaration order, repeated paths, source filenames, strictness, and append
settings. They are retried after subsequent include content is merged.
A later operation on the same path, a parent, or a child cannot overtake a
pending operation; unrelated paths can proceed. Parent directives remain last.
Named-list edits cannot be deferred or marked optional: an edit blocked by an
unresolved overlapping operation is an error.

An explicitly optional target is skipped if it is still absent when the
operation is finalized:

```yaml
__meta__:
  kind: fragment
  optional_paths:
    - post.time_containment.run_mode

override:
  post.time_containment.run_mode: reco
```

`optional_paths` contains exact dotted paths without operator suffixes. Each
path must match an `override:` or `remove:` directive in the same file; it is
not inherited by included files. Optionality permits missing targets, never
wrong types, malformed operations, or missing named stages. Deferred optional
assignments still apply if their targets become available.

Removing an absent list value or dictionary member with `-` is idempotent.
The containing collection must exist unless its path is explicitly optional
(or the operation's strictness allows a warning). Explicit `remove:` deletes
a configuration path and follows the same strict/optional policy for both
missing parents and missing leaf keys.

**Migration:** declare deliberately optional paths in the file containing the
operation. Resolve typos and unintentionally missing parents instead of marking
them optional. Configurations relying on an earlier deferred operation
overwriting a later one now obey declaration order; repeated deferred appends
are no longer collapsed into one operation.

### List Append Mode

Controls duplicate behavior when appending to lists:

- **`list_append: "append"`**: Allow duplicates (faster)
- **`list_append: "unique"`**: Prevent duplicates (safer)

```yaml
__meta__:
  list_append: "unique"

override:
  parsers+: [meta, run_info]  # Won't duplicate if already present
```

## Version Compatibility

### Compatibility Constraints

Declare version requirements to ensure configs work together:

```yaml
# model/model_260107.yaml
__meta__:
  version: "260107"
  compatible_with:
    base: "==260107"      # Exact version
    io: ">=260101"        # Minimum version
    post: ">=260101"      # Minimum version
```

### Supported Operators

- `==` - Exact match
- `>=` - Minimum version
- `<=` - Maximum version
- `>` - Greater than
- `<` - Less than
- `!=` - Not equal

### Deferred Validation

The loader performs **deferred compatibility checking** to support forward references:

```yaml
# top_level.yaml
include:
  - base/base_260107.yaml
  - io/io_260107.yaml
  - model/model_260107.yaml    # Requires "post >= 260107"
  - post/post_260107.yaml       # Loaded AFTER model
```

**Process:**
1. Load all includes recursively
2. Accumulate component versions automatically
3. Validate all compatibility constraints together

This allows components to reference each other regardless of include order.

### Component Inference

The loader automatically infers component names from directory structure:

```yaml
# base/base_260107.yaml
__meta__:
  version: "260107"
# → Automatically registers: components: {base: "260107"}

# io/io_260107.yaml  
__meta__:
  version: "260107"
# → Automatically registers: components: {io: "260107"}
```

## Modifier System

### Priority-Based Application

Modifiers are applied in order of priority (lower = first):

```yaml
# mod_data.yaml
__meta__:
  name: "data"
  priority: 10        # Applied first

# mod_calibration.yaml
__meta__:
  name: "4ms"
  priority: 20        # Applied second

# mod_lite.yaml
__meta__:
  name: "lite"
  priority: 50        # Applied last
```

### Data Type Targeting

Specify which data types a modifier supports:

```yaml
__meta__:
  name: "numi"
  applies_to: [mc, data]    # Both Monte Carlo and real data

# vs.

__meta__:
  name: "data"
  applies_to: [data]        # Real data only
```

### Dependencies and Conflicts

Declare modifier relationships:

```yaml
__meta__:
  name: "unblind"
  requires: [data]           # Must apply 'data' first
  conflicts_with: []

# vs.

__meta__:
  name: "4ms"
  requires: []
  conflicts_with: [8ms]      # Mutually exclusive
```

## Complete Examples

### Basic Training Config

```yaml
# train.yaml
__meta__:
  version: "260107"
  date: "2026-01-07"
  description: "Basic training configuration"
  kind: "bundle"

include: base_config.yaml

override:
  io.loader.batch_size: 16
  model.learning_rate: 0.001

model:
  provider: uresnet
  depth: 5
  filters: 16
```

### Production Config with Modifiers

```yaml
# icarus_production.yaml
__meta__:
  name: "icarus_full_chain_260107"
  version: "260107"
  date: "2026-01-07"
  description: "ICARUS production with data modifiers"
  kind: "bundle"
  components:
    base: "260107"
    io: "260107"
    model: "260107"
    post: "260107"

include:
  - base/base_260107.yaml
  - io/io_260107.yaml
  - model/model_260107.yaml
  - post/post_260107.yaml
  - modifier/mod_data_260107.yaml
  - modifier/mod_4ms_260107.yaml
```

### Data Modifier

```yaml
# mod_data_260107.yaml
__meta__:
  name: "data"
  version: "260107"
  extends: "data"
  date: "2026-01-07"
  priority: 10
  applies_to: [data]

override:
  post.apply_calibrations:
    gain:
      gain: [76.02, 75.29, 77.36, 77.1]
    recombination:
      model: mbox
      efield: 0.4938
    lifetime:
      lifetime_db: /path/to/lifetime.db
```

### Model Config with Weights

```yaml
# model_260107.yaml
__meta__:
  version: "260107"
  date: "2026-01-07"
  description: "Full chain model with trained weights"
  compatible_with:
    base: "==260107"
    io: ">=260107"
    post: ">=260107"
  weights:
    path: /path/to/weights/snapshot-7999.ckpt

include: model_common.yaml

override:
  model.weight_path: /path/to/weights/snapshot-7999.ckpt
  model.modules.chain.use_checkpointing: true
```

### Removing Unwanted Features

```yaml
# production.yaml
include: development_config.yaml

# Remove development settings
remove:
  - base.debug_mode
  - io.loader.shuffle
  - model.detect_anomaly

override:
  # Set production values
  io.loader.num_workers: 16
  base.log_level: warning
  
  # Set optional features to null
  model.profiler: null
  model.visualizer: null
```

## API Reference

### Functions

#### `load_config_file(cfg_path, download=True)`

Load a YAML file, resolve includes and directives, and validate metadata.
Returns the processed configuration dictionary. Set `download=False` to retain
`!download` placeholders without fetching files.

#### `load_config(config_str, root_dir=None, download=True)`

Load a YAML **string** with the same processing. `root_dir` supplies the base
for relative include paths; file loading uses the file's own directory.

```python
from spine.config import apply_overrides, load_config, load_config_file

config = load_config_file('config.yaml', download=False)
config = apply_overrides(config, ['io.loader.batch_size=16'])
config = load_config('include: base.yaml', root_dir='/path/to/configs')
```

Strictness belongs in each source file's `__meta__.strict` metadata. Loading
raises the typed exceptions below for invalid includes, operations, or metadata.

#### `apply_overrides(config, overrides)`

Apply a list of CLI-style `path=value` strings to a resolved dictionary and
return it. The `+`, `-`, and `~` path suffixes support the same collection and
named-list operations as YAML directives.

#### `extract_metadata(config_dict, cfg_path=None)`

Import from `spine.config.meta`. Extract and validate metadata, filling in
defaults even when `__meta__` is absent. `cfg_path` identifies the source file.

#### `set_nested_value(config, key_path, value, delete=False, strict="error", only_if_exists=False)`

Import from `spine.config.operations`. Set a dot-separated path, returning
`(config, success)`. `None` is a literal value; use `delete=True` to remove a
key. `only_if_exists=True` defers assignments whose target does not yet exist.

### Constants

```python
from spine.config.api import API_VERSION, META_KEY

API_VERSION  # Current config API version
META_KEY     # Metadata key name ("__meta__")
```

### Exceptions

```python
from spine.config import (
    ConfigError,              # Base exception
    ConfigIncludeError,       # Include errors
    ConfigCycleError,         # Circular includes
    ConfigPathError,          # Invalid paths
    ConfigTypeError,          # Type errors
    ConfigOperationError,     # Invalid operations
    ConfigValidationError,    # Compatibility errors
)
```

## Best Practices

1. **Always add metadata to production configs:**
   ```yaml
   __meta__:
     version: "YYMMDD"
     date: "YYYY-MM-DD"
     description: "Clear description"
   ```

2. **Use appropriate `kind`:**
   - `"bundle"` for complete configs
   - `"mod"` for modifiers
   - `"fragment"` for reusable, intentionally unversioned pieces

3. **Set `strict` based on `kind`:**
   - `"error"` for bundles (catch problems early)
   - `"warn"` for mods (allow flexibility)
   - `"error"` for fragments (catch invalid shared configuration)

4. **Use compatibility constraints:**
   ```yaml
   __meta__:
     compatible_with:
       base: ">=260107"
       io: ">=260107"
   ```

5. **Document with tags:**
   ```yaml
   __meta__:
     tags: [production, detector-name, purpose]
   ```

6. **Use `list_append: "unique"` with multiple modifiers:**
   ```yaml
   __meta__:
     list_append: "unique"
   ```

7. **Organize by component:**
   ```
   config/
     base/
       base_260107.yaml
     io/
       io_260107.yaml
     model/
       model_260107.yaml
     post/
       post_260107.yaml
     modifier/
       mod_data_260107.yaml
   ```

## Troubleshooting

### Missing Metadata Warning

```
UserWarning: Included file 'base.yaml' has no __meta__ block.
```

**Fix:** Add metadata to the file:

```yaml
__meta__:
  version: "260107"
  description: "What this config does"
```

For an intentionally unversioned shared fragment, declare it explicitly:

```yaml
__meta__:
  kind: fragment
```

### Compatibility Error

```
ConfigValidationError: io: parent version 240719 does not satisfy >=260107
```

**Fix:** Update parent component or adjust compatibility constraint

### Missing Operation Target

Collection operations and removals retain their source file's `__meta__.strict`
policy when deferred until final resolution. Add the missing target to the
base config, or declare its exact path in that source's `optional_paths` when
absence is intentional. Optional paths do not suppress invalid container types.
Unresolved ordinary assignments currently emit a `FutureWarning`; named-list
edits require their target immediately.

### Circular Include

```
ConfigCycleError: Circular include detected: a.yaml -> b.yaml -> a.yaml
```

**Fix:** Reorganize includes to break the cycle

## Migration Guide

### From `spine.utils.config` (v0.8.1)

The configuration system has been moved and enhanced:

**Old:**
```python
from spine.utils.config import load_config
```

**New:**
```python
from spine.config import load_config
```

**What's new in v0.9.0:**
- File composition with `include:`
- Parameter overrides with `override:`
- Key removal with `remove:`; `null` remains a value
- Metadata system with `__meta__`
- Version compatibility checking
- Typed exception hierarchy
- Command-line `--set` support

Legacy implementation selectors remain supported with deprecation warnings; use
`provider` for new descriptors. Replace YAML `args`/`kwargs` with keyword
parameters under `config` (or inline), and do not mix the two parameter forms.

# Temporary ND-LAr PPN memory diagnostic

This branch is based on v1.5.7. It only adds instrumentation; no model, loss,
matching algorithm, optimizer, sampler, cache eviction or memory-peak reset is
changed. Delete the branch after the diagnosis. No release is intended.

Use the regular 1.5.7 container and point spine-prod at this shared checkout with
`--spine /absolute/path/to/checkout` (`--spine-path` is equivalent). No installation
of the checkout is required. Use a new diagnostic workspace/continuation directory:
relaunching an existing continuation manifest does not rewrite its saved options.

`PPN_DIAG ` lines in stdout are flushed JSON, local to each rank. They contain:

- iteration, epoch, train/validation mode, PID and distributed rank;
- global entries, file indices and file-local entries for the entire local batch;
- input voxel and parsed PPN target counts for each event;
- actual matching coordinate/target counts, dtype, element size and pair count;
- current allocated/reserved/free memory, lifetime peak allocated memory,
  inactive split bytes and allocation retry count (all memory fields are bytes);
- phases `batch_start`, `before_match`, `after_distance`, `after_match`, or `oom`.

Match `entry`/`file_entry_index` to the CPU scan CSV to recover run/subrun/event IDs.
The actual PPN output-site count can differ from the input voxel count. An OOM
record is captured after stack unwinding from the failing operation, so its memory
counters need not equal those at the instant of failure; the original exception
text and the immediately preceding records are also retained.

There is no explicit GPU synchronization; this is not a timing benchmark.
Diagnostics are enabled by default on this temporary branch. Setting
`SPINE_PPN_DIAGNOSTICS=0` inside the job disables them for a control run.

Return the full stdout/stderr, scheduler script, metadata and training CSVs,
including the logs from all continuation attempts if a pause occurs.

Logging Module
==============

The :mod:`spine.logging` package owns human-readable logging, structured CSV
metric logging, and run-level log coordination. :class:`CSVLogger` writes
analysis and training metrics; it is not a generic SPINE event-output writer.

Distributed progress output
---------------------------

Stdout still reports every iteration by default (base.log_step: 1).
Distributed runs print a compact two-line summary on global rank zero, with the
minimum/maximum iteration time and peak allocated GPU memory across ranks.
Loss and accuracy are arithmetic means of the per-rank scalar values. Training
metrics have already been reduced globally; validation progress averages the
current batch's rank metrics, while the final validation summary remains the
authoritative result for the complete pass.

Progress lines fit within 100 columns. The full date is printed in the startup
runtime report; progress uses only the time of day. Subsecond rank timing ranges
are shown in milliseconds. For example::

   Iter 999 | epoch 125.000 | train | 8 ranks | 15:38:07
     loss 0.0013 | acc 1.0000 | time 58-62 ms | GPU peak 0.34-0.34 GB

For diagnostic per-rank tables, set base.log_ranks: true (or pass
--set base.log_ranks=true). This also applies to on-the-fly validation.
Neither option changes the frequency or contents of per-rank CSV records.

Compact summaries gather a fixed-size numeric tensor rather than serialized
Python strings. Neither compact nor detailed logging inserts a separate barrier
before its collective. This reduces presentation work but does not eliminate
logging communication or guarantee a throughput improvement. Benchmark total
elapsed time: iteration timers exclude the subsequent logging work.

Under an external launcher such as torchrun, the CLI banner and startup
header are printed only by global rank zero. Warnings and errors remain visible.

CUDA cache clearing
-------------------

For workloads with occasional large batches, the driver can release unused
PyTorch allocator blocks before loading the next batch. Each rank checks its
own current CUDA device. Clearing cannot free live tensors or guarantee that
a batch will fit. Leave this option off unless the workload needs it.

.. code-block:: yaml

   base:
     cuda_cache:
       clear_threshold: 0.5
       clear_step: null
       clear_epoch: null

* ``clear_threshold`` is a fraction strictly between zero and one. The example
  clears when PyTorch reserves more than half of total device memory,
  including memory occupied by live tensors.
* ``clear_step`` and ``clear_epoch`` accept positive integers. For example,
  ``clear_step: 100`` clears before the next batch after every 100 completed
  iterations. With ``clear_epoch: 1``, the driver clears before the first
  batch after each epoch boundary. Resumed runs use restored progress.
* Training and inference use all configured triggers. Checkpoint validation
  uses the threshold and restarts the step counter on each validation pass.
  It does not advance the training epoch counter.

Each trigger defaults to ``null``. Multiple matches clear just once. CPU runs
and configurations without active triggers keep the existing log schema.
When enabled, per-rank logs record ``cuda_cache_cleared`` (0 or 1) and
``cuda_cache_time`` (seconds spent checking and clearing, included in
``iteration_time``). The timer measures host elapsed time without adding a
CUDA synchronization or distributed barrier. Later allocation costs appear
elsewhere in the iteration.

.. currentmodule:: spine.logging

.. autosummary::
   :toctree: generated

   CSVLogger
   LogManager
   MainProcessFilter
   configure_rank_logging
   logger

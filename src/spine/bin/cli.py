#!/usr/bin/env python3
"""Comprehensive CLI entry point that handles torch imports conditionally."""

import argparse
import os
import pathlib
import sys
from textwrap import dedent
from warnings import warn

import yaml

from spine.banner import format_banner
from spine.bin.dataset import (
    DatasetSelection,
    add_dataset_arguments,
    apply_dataset_selection,
    apply_validation_dataset_selection,
)
from spine.bin.info import get_version, show_info
from spine.bin.weight import apply_module_weight_overrides
from spine.config import (
    apply_overrides,
    load_config,
    load_config_file,
    to_inference_config,
)
from spine.config.factory import resolve_module_provider
from spine.config.loader import resolve_config_path, resolve_downloads
from spine.logging import configure_rank_logging


def main(
    config: str,
    source: list[str] | None,
    source_list: str | list[str] | None,
    output: str | None,
    output_dir: str | None,
    output_suffix: str | None,
    n: int | None,
    nskip: int | None,
    entry_list: str | None,
    skip_entry_list: str | None,
    log_dir: str | None,
    weight_prefix: str | None,
    weight_path: str | None,
    weight_list: str | None,
    config_overrides: list[str] | None,
    entry_filter: str | None = None,
    module_weight: list[str] | None = None,
    val_source: list[str] | None = None,
    val_source_list: str | list[str] | None = None,
    run_event_list: str | None = None,
    skip_run_event_list: str | None = None,
    entry_fraction_range: tuple[float, float] | None = None,
    val_n: int | None = None,
    val_nskip: int | None = None,
    val_entry_list: str | None = None,
    val_skip_entry_list: str | None = None,
    val_run_event_list: str | None = None,
    val_skip_run_event_list: str | None = None,
    val_entry_fraction_range: tuple[float, float] | None = None,
    val_entry_filter: str | None = None,
    world_size: int | None = None,
    batch_size: int | None = None,
    minibatch_size: int | None = None,
    num_workers: int | None = None,
    epochs: float | None = None,
    iterations: int | None = None,
    tensorboard: bool | None = None,
    tensorboard_dir: str | None = None,
    resume: bool | None = None,
    graceful_stop_file: str | None = None,
    inference: bool = False,
    export_weights: str | None = None,
    includes: list[str] | None = None,
) -> None:
    """Main driver for training/validation/inference/analysis.

    Performs these basic functions:
    - Update the configuration with the command-line arguments
    - Run the appropriate piece of code

    Parameters
    ----------
    config : str
        Path to the configuration file
    source : list[str], optional
        Input paths, optionally written as ``target=path`` for a composite
        dataset source
    source_list : str or list[str], optional
        Path to a text file containing data file paths, optionally qualified by
        a composite-dataset source name. A list supports multiple targets.
    output : str, optional
        Path to the output file
    output_dir : str, optional
        Path to the output directory
    output_suffix : str, optional
        Suffix to append to generated output file names
    n : int, optional
        Number of iterations to run
    nskip : int, optional
        Number of dataset entries to skip
    entry_list : str, optional
        Path to a text file containing a list of entries to process
    skip_entry_list : str, optional
        Path to a text file containing a list of entries to skip
    log_dir : str, optional
        Path to the directory for storing the training log
    weight_prefix : str, optional
        Path to the directory for storing the training weights
    weight_path : str, optional
        Path to a weight file or pattern for multiple weight files to load
        the model weights
    weight_list : str, optional
        Path to a text file containing a list of weight file paths to load
        the model weights
    config_overrides : list[str], optional
        List of config overrides in the form "key.path=value"
    entry_filter : str, optional
        File-aware eligibility manifest for the input dataset
    module_weight : list[str], optional
        Module checkpoint overrides in the form ``MODULE=PATH``
    val_source : list[str], optional
        Validation paths, optionally written as ``target=path`` for a
        composite dataset source
    val_source_list : str or list[str], optional
        Validation file-list paths, optionally qualified by composite-dataset
        source names
    run_event_list : str, optional
        Path to run/subrun/event triplets to process
    skip_run_event_list : str, optional
        Path to run/subrun/event triplets to skip
    entry_fraction_range : tuple[float, float], optional
        Half-open fractional range of input entries to process
    val_n : int, optional
        Number of validation entries to process
    val_nskip : int, optional
        Number of initial validation entries to skip
    val_entry_list : str, optional
        Path to validation entry indexes to process
    val_skip_entry_list : str, optional
        Path to validation entry indexes to skip
    val_run_event_list : str, optional
        Path to validation run/subrun/event triplets to process
    val_skip_run_event_list : str, optional
        Path to validation run/subrun/event triplets to skip
    val_entry_fraction_range : tuple[float, float], optional
        Half-open fractional range of validation entries to process
    val_entry_filter : str, optional
        File-aware eligibility manifest for the validation dataset
    world_size : int, optional
        Number of local processes/devices to use
    batch_size : int, optional
        Global loader batch size
    minibatch_size : int, optional
        Per-process loader batch size
    num_workers : int, optional
        Number of data-loader worker processes
    epochs : float, optional
        Number of training epochs
    iterations : int, optional
        Number of driver iterations to run
    tensorboard : bool, optional
        Whether to enable TensorBoard scalar logging
    tensorboard_dir : str, optional
        TensorBoard output directory, relative to ``log_dir`` when not absolute
    resume : bool, optional
        Command-line override for complete training-state restoration. ``None``
        leaves resume selection to the configuration and automatic defaults.
    graceful_stop_file : str, optional
        Marker file whose presence requests graceful validation, checkpointing
        and successful training completion at the next minibatch boundary.
    inference : bool, default False
        Convert a training configuration to deterministic inference before
        applying command-line overrides.
    export_weights : str, optional
        Compose the configured model checkpoints into one CPU inference
        checkpoint and exit without initializing data I/O.
    includes : list[str], optional
        Additional configuration files to include in order after the base
        configuration and before command-line overrides.
    """
    # Identify the application before configuration loading, which may itself
    # trigger download/cache messages or validation warnings.
    rank = int(os.environ["RANK"]) if "RANK" in os.environ else None
    configure_rank_logging(rank)
    main_process = rank is None or rank == 0
    if main_process:
        print(format_banner(get_version()), end="")
        print("\nStartup\n-------")
        print(f"Configuration: {config}")
        for path in includes or []:
            print(f"Include:       {path}")

    # Load the configuration tools to find the appropriate config file
    cfg_file = resolve_config_path(config, current_dir=os.getcwd())

    # Preserve downloads until composition and CLI overrides select the
    # resources that will actually be used.
    if includes:
        # Compose one YAML bundle so directives and compatibility checks can
        # refer to earlier includes, just as in a hand-written wrapper.
        bundle = yaml.safe_dump({"include": [cfg_file, *includes]})
        cfg = load_config(bundle, root_dir=os.getcwd(), download=False)
    else:
        cfg = load_config_file(cfg_file, download=False)

    # If there is no base block, build one
    if "base" not in cfg:
        cfg["base"] = {}

    # Propagate the configuration parent directory to enable relative paths
    parent_path = str(pathlib.Path(cfg_file).parent)
    cfg["base"]["parent_path"] = parent_path

    # Validate mutually exclusive arguments before applying them to the configuration
    if batch_size is not None and minibatch_size is not None:
        raise ValueError("--batch-size and --minibatch-size are mutually exclusive.")
    if epochs is not None and iterations is not None:
        raise ValueError("--epochs and --iterations are mutually exclusive.")
    if tensorboard is False and tensorboard_dir is not None:
        raise ValueError("--tensorboard-dir cannot be used with --no-tensorboard.")

    # Build dataset selection objects for training and validation. These objects
    # are used to apply the selection to the configuration and to validate that
    # the selection is compatible with the configuration.
    input_selection = DatasetSelection(
        source=source,
        source_list=source_list,
        entry_filter=entry_filter,
        n_entry=n,
        n_skip=nskip,
        entry_list=entry_list,
        skip_entry_list=skip_entry_list,
        run_event_list=run_event_list,
        skip_run_event_list=skip_run_event_list,
        entry_fraction_range=entry_fraction_range,
    )
    validation_selection = DatasetSelection(
        source=val_source,
        source_list=val_source_list,
        entry_filter=val_entry_filter,
        n_entry=val_n,
        n_skip=val_nskip,
        entry_list=val_entry_list,
        skip_entry_list=val_skip_entry_list,
        run_event_list=val_run_event_list,
        skip_run_event_list=val_skip_run_event_list,
        entry_fraction_range=val_entry_fraction_range,
    )
    if inference and validation_selection.configured:
        raise ValueError(
            "Validation dataset overrides cannot be used with --inference."
        )

    # Convert the loaded training configuration before applying explicit CLI
    # overrides, so command-line arguments remain authoritative.
    if inference:
        cfg = to_inference_config(cfg)

    # Apply checkpoint selection before considering runtime I/O. Weight export
    # is deliberately valid for a model-only configuration.
    if weight_path is not None:
        cfg["model"]["weight_path"] = weight_path
    if weight_list is not None:
        cfg["model"]["weight_list"] = weight_list
    if module_weight:
        if "model" not in cfg:
            raise KeyError("--module-weight requires a `model` block.")
        apply_module_weight_overrides(cfg["model"], module_weight)

    # Weight composition is terminal. Apply generic model/config overrides,
    # then exit before validating or initializing any data runtime machinery.
    if export_weights is not None:
        from spine.model import export_model_weights

        cfg = apply_overrides(cfg, config_overrides)
        cfg = resolve_downloads(cfg)
        if main_process:
            print()
        digest = export_model_weights(cfg, export_weights)
        print(f"Exported composed weights: {export_weights}")
        print(f"SHA-256: {digest}")
        return

    # The configuration must minimally contain an IO block
    if "io" not in cfg:
        raise KeyError("Configuration file must contain an `io` block.")

    # Dataset selection routing is shared between ordinary and composite input.
    apply_dataset_selection(cfg["io"], input_selection)

    # Validation source selectors follow the training dataset topology while
    # remaining independent of the training paths themselves.
    if validation_selection.configured:
        validation = cfg.setdefault("validation", {})
        if not isinstance(validation, dict):
            raise TypeError("The `validation` block must be a mapping.")
        apply_validation_dataset_selection(
            validation,
            cfg["io"],
            validation_selection,
        )

    # Override runtime and loader resource settings. Batch shape and worker
    # count are loader properties, while process count and duration belong to
    # the driver base configuration.
    if world_size is not None:
        cfg["base"]["world_size"] = world_size
    if epochs is not None:
        cfg["base"]["epochs"] = epochs
        cfg["base"].pop("iterations", None)
    elif iterations is not None:
        cfg["base"]["iterations"] = iterations
        cfg["base"].pop("epochs", None)

    loader_overrides = {
        "batch_size": batch_size,
        "minibatch_size": minibatch_size,
        "num_workers": num_workers,
    }
    if any(value is not None for value in loader_overrides.values()):
        loader = cfg["io"].get("loader")
        if loader is None:
            raise KeyError(
                "--batch-size, --minibatch-size, and --num-workers require "
                "an `io.loader` block."
            )
        if batch_size is not None:
            loader["batch_size"] = batch_size
            loader.pop("minibatch_size", None)
        elif minibatch_size is not None:
            loader["minibatch_size"] = minibatch_size
            loader.pop("batch_size", None)
        if num_workers is not None:
            loader["num_workers"] = num_workers

    # Override the output configuration if provided
    writer = cfg["io"].get("writer")
    if writer is not None:
        cache_output = resolve_module_provider(writer, warn_deprecated=False) == "cache"
        if cache_output and (output_dir is not None or output_suffix is not None):
            raise ValueError(
                "--output-dir and --output-suffix do not apply to a cache "
                "repository; provide its complete path with --output."
            )
        if output is not None:
            output_key = "path" if cache_output else "file_name"
            writer[output_key] = output
            if cache_output:
                writer.pop("file_name", None)
        if output_dir is not None:
            writer["directory"] = output_dir
        if output_suffix is not None:
            writer["suffix"] = output_suffix
    elif output is not None or output_dir is not None or output_suffix is not None:
        warn(
            "No `io.writer` is configured; output options are ignored.",
            stacklevel=2,
        )

    # Override logging and weight storage paths if provided
    if log_dir is not None:
        cfg["base"]["log_dir"] = log_dir
    if graceful_stop_file is not None:
        cfg["base"]["graceful_stop_file"] = graceful_stop_file

    if tensorboard is not None:
        if tensorboard is False:
            cfg["base"]["tensorboard"] = False
        elif not isinstance(cfg["base"].get("tensorboard"), dict):
            cfg["base"]["tensorboard"] = True
    if tensorboard_dir is not None:
        tensorboard_cfg = cfg["base"].get("tensorboard")
        if not isinstance(tensorboard_cfg, dict):
            tensorboard_cfg = {}
            cfg["base"]["tensorboard"] = tensorboard_cfg
        tensorboard_cfg["log_dir"] = tensorboard_dir

    if weight_prefix is not None:
        train_cfg = cfg.get("train", cfg["base"].get("train"))
        if train_cfg is None:
            raise KeyError(
                "--weight_prefix flag provided: must specify a `train` block."
            )
        train_cfg["weight_prefix"] = weight_prefix

    # Apply an explicit resume override to either supported train location.
    if resume is not None:
        train_cfg = cfg.get("train", cfg["base"].get("train"))
        if train_cfg is None:
            raise KeyError("--resume/--no-resume requires a `train` block.")
        train_cfg["resume"] = resume

    # Generic overrides remain last for ordinary runs, preserving their
    # precedence over dedicated runtime flags.
    cfg = apply_overrides(cfg, config_overrides)

    # Override distributed settings from environment variables (SLURM/torchrun)
    # This handles multi-node training where each process sees 1 GPU but is part
    # of a larger distributed group
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        launcher_world_size = int(os.environ["WORLD_SIZE"])
        if world_size is not None and world_size != launcher_world_size:
            raise ValueError(
                f"--world-size={world_size} conflicts with launcher "
                f"WORLD_SIZE={launcher_world_size}."
            )
        cfg["base"]["world_size"] = launcher_world_size
        cfg["base"]["distributed"] = True

    # Resource messages belong to Startup, before runtime initialization.
    cfg = resolve_downloads(cfg)
    if main_process:
        print()

    # For actual training/inference, we need the main functionality
    from spine.main import run

    # Run the main function
    run(cfg)


def build_parser() -> argparse.ArgumentParser:
    """Build the authoritative SPINE command-line parser.

    Returns
    -------
    argparse.ArgumentParser
        Parser containing every supported ``spine`` option.
    """
    parser = argparse.ArgumentParser(
        description="SPINE - Scalable Particle Imaging with Neural Embeddings",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=dedent("""\
            Examples:
              spine --version
                  Show version information.
              spine --info
                  Show system and dependency information.
              spine -c config.yaml
                  Run training or inference from a configuration file.
              spine -c config.yaml --include data.yaml --include lite.yaml
                  Apply additional configuration files in order.
              spine -c config.yaml --set io.loader.batch_size=8
                  Override a configuration parameter.
              spine -c config.yaml --set base.iterations=1000 \\
                --set io.loader.batch_size=16
                  Override multiple configuration parameters.
              spine -c config.yaml --set model.detect_anomaly=true
                  Enable PyTorch anomaly detection.
              spine -c config.yaml \\
                --source primary=raw.root cache=train.spine-cache
                  Override the sources of a composite dataset.
              spine -c config.yaml --weight-path full-chain.ckpt \\
                --module-weight uresnet_ppn=uresnet.ckpt
                  Override one module after loading a global checkpoint.
              spine -c config.yaml \\
                --module-weight uresnet_ppn=uresnet.ckpt \\
                --module-weight graph_spice=graph-spice.ckpt \\
                --export-weights full-chain.ckpt
                  Compose component checkpoints into one inference artifact.
              spine --help
                  Show this help message.

            For ML training/inference, use the released SPINE container or
            install a compatible PyTorch, PyG, and sparse-convolution ecosystem
            manually.
            """),
    )

    # Add a version command
    parser.add_argument(
        "--version", "-v", action="version", version=f"SPINE {get_version()}"
    )

    # Add basic info command
    parser.add_argument(
        "--info",
        "-i",
        action="store_true",
        help="Show system and dependency information",
    )

    # Configuration is required for execution, but informational commands must
    # remain usable before a runtime or configuration has been selected.
    parser.add_argument(
        "-c",
        "--config",
        required=False,
        help="Path to the configuration file (requires torch dependencies)",
    )

    parser.add_argument(
        "--include",
        action="append",
        dest="includes",
        metavar="PATH",
        help="Include a YAML file after the base configuration and before CLI "
        "overrides. Repeat to include multiple files in order.",
    )

    # Main and validation datasets expose the same selection contract.
    add_dataset_arguments(parser)
    add_dataset_arguments(parser, validation=True)

    # Add output arguments
    parser.add_argument("-o", "--output", help="Path to the output file")
    parser.add_argument("--output-dir", help="Path to the output directory")
    parser.add_argument(
        "--output-suffix", help="Suffix to append to generated output file names"
    )

    # Add logging and weight storage arguments
    parser.add_argument(
        "--log-dir", help="Path to the directory for storing the training log"
    )

    # Add launch-resource and training-duration arguments
    parser.add_argument(
        "--world-size",
        type=int,
        help="Number of local processes/devices (multi-node launchers set WORLD_SIZE)",
    )
    batch_group = parser.add_mutually_exclusive_group()
    batch_group.add_argument(
        "--batch-size", type=int, help="Global data-loader batch size"
    )
    batch_group.add_argument(
        "--minibatch-size", type=int, help="Per-process/GPU data-loader batch size"
    )
    parser.add_argument(
        "--num-workers", type=int, help="Number of data-loader worker processes"
    )
    duration_group = parser.add_mutually_exclusive_group()
    duration_group.add_argument(
        "--epochs", type=float, help="Number of training epochs"
    )
    duration_group.add_argument(
        "--iterations", type=int, help="Number of driver iterations to run"
    )

    parser.add_argument(
        "--tensorboard",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable TensorBoard scalar logging; use --no-tensorboard to disable",
    )
    parser.add_argument(
        "--tensorboard-dir",
        help="TensorBoard directory (defaults to <log-dir>/tensorboard)",
    )

    parser.add_argument(
        "--weight-prefix", help="Path to the directory for storing the training weights"
    )

    # Add path to weight file or pattern for loading model weights
    weight_group = parser.add_mutually_exclusive_group()
    weight_group.add_argument(
        "--weight-path",
        help="Path string a weight file or pattern for multiple weight "
        "files to load model weights",
    )
    weight_group.add_argument(
        "--weight-list",
        help="Path to a text file containing a list of weight file paths",
    )
    parser.add_argument(
        "--module-weight",
        action="extend",
        nargs="+",
        metavar="MODULE=PATH",
        help="Checkpoint for a configured model module; accepts one or more "
        "MODULE=PATH assignments",
    )
    parser.add_argument(
        "--export-weights",
        metavar="PATH",
        help="Compose configured checkpoints into one CPU inference artifact",
    )

    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Resume all available training state from the configured checkpoint; "
        "use --no-resume for weights-only initialization",
    )

    parser.add_argument(
        "--graceful-stop-file",
        metavar="PATH",
        help="Stop-file marker polled by rank zero at minibatch boundaries",
    )

    parser.add_argument(
        "--inference",
        action="store_true",
        help="Convert a training configuration to inference before running it",
    )

    # Add option to dynamically override any config parameter using dot notation
    # (e.g., --set io.loader.batch_size=8)
    parser.add_argument(
        "--set",
        action="append",
        dest="config_overrides",
        metavar="KEY=VALUE",
        help="Override any config parameter using dot notation "
        "(e.g., --set io.loader.batch_size=8). "
        "Can be used multiple times for multiple overrides.",
    )

    return parser


def cli() -> None:
    """Parse command-line arguments and run the requested SPINE operation."""
    # Report continuation support without constructing a training run
    if sys.argv[1:] == ["--continuation-contract"]:
        print("2")
        return

    parser = build_parser()

    # Parse the arguments
    args = parser.parse_args()

    # If no arguments provided and no config, show help
    if len(sys.argv) == 1:
        parser.print_help()
        return

    # Handle version and info without torch
    if args.info:
        show_info()
        return

    if args.config is None:
        parser.error("the following arguments are required: -c/--config")

    config_file = args.config

    # For actual training/inference, call the main function
    main(
        config=config_file,
        includes=args.includes,
        source=args.source,
        source_list=args.source_list,
        output=args.output,
        output_dir=args.output_dir,
        output_suffix=args.output_suffix,
        n=args.num_entries,
        nskip=args.nskip,
        entry_list=args.entry_list,
        skip_entry_list=args.skip_entry_list,
        entry_filter=getattr(args, "entry_filter", None),
        log_dir=args.log_dir,
        weight_prefix=args.weight_prefix,
        weight_path=args.weight_path,
        weight_list=args.weight_list,
        config_overrides=args.config_overrides,
        module_weight=args.module_weight,
        val_source=args.val_source,
        val_source_list=args.val_source_list,
        run_event_list=args.run_event_list,
        skip_run_event_list=args.skip_run_event_list,
        entry_fraction_range=args.entry_fraction_range,
        val_n=args.val_num_entries,
        val_nskip=args.val_nskip,
        val_entry_list=args.val_entry_list,
        val_skip_entry_list=args.val_skip_entry_list,
        val_run_event_list=args.val_run_event_list,
        val_skip_run_event_list=args.val_skip_run_event_list,
        val_entry_fraction_range=args.val_entry_fraction_range,
        val_entry_filter=getattr(args, "val_entry_filter", None),
        world_size=args.world_size,
        batch_size=args.batch_size,
        minibatch_size=args.minibatch_size,
        num_workers=args.num_workers,
        epochs=args.epochs,
        iterations=args.iterations,
        tensorboard=args.tensorboard,
        tensorboard_dir=args.tensorboard_dir,
        resume=args.resume,
        graceful_stop_file=args.graceful_stop_file,
        inference=args.inference,
        export_weights=args.export_weights,
    )


if __name__ == "__main__":
    cli()

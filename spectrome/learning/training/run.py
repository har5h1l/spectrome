"""Run one training experiment or a declared batch."""

from pathlib import Path
import time

from ..analysis import analyze_run
from ..paths import RESULTS
from .loocv import run_loocv
from .nested_cv import nested_cross_validate
from .queue import (
    validate_run_inputs, load_training_runs, queue_run_directory, queue_run_arguments,
    completed_run_matches, parse_run_arguments, load_nested_protocol,
)
from .records import (
    initialize_run, run_log, prepare_run_cache, record_training_complete,
    record_run_complete, record_run_failure,
)
from .settings import DEFAULT_PARAMETERS

HIDDEN_SIZES = DEFAULT_PARAMETERS["hidden_sizes"]
OMEGA_SCALE = DEFAULT_PARAMETERS["omega_scale"]
EPOCHS = DEFAULT_PARAMETERS["epochs"]
LEARNING_RATE = DEFAULT_PARAMETERS["learning_rate"]
SEED = DEFAULT_PARAMETERS["seed"]


def run_experiment(run_dir=None, *, data_dir=None, hidden_sizes=HIDDEN_SIZES,
                   omega_scale=OMEGA_SCALE, epochs=EPOCHS,
                   learning_rate=LEARNING_RATE, seed=SEED,
                   subjects=None, frequencies_hz=None, preprocessing_id=None,
                   activation="tanh", tau_e_conditioned=False, filters=None,
                   cache_source=None, protocol=None,
                   training_runs_path=None):
    """Prepare data, run the requested CV procedure, and analyze its outputs.

    ``filters`` (a ``filters`` config) replaces the flat MLP settings
    ``hidden_sizes``, ``omega_scale``, ``activation`` and ``tau_e_conditioned``,
    which must then stay at their defaults.
    """
    # Validate settings before creating the output folder.
    parameters = {
        "hidden_sizes": hidden_sizes, "omega_scale": omega_scale,
        "epochs": epochs, "learning_rate": learning_rate, "seed": seed, "activation": activation,
        "tau_e_conditioned": tau_e_conditioned,
    }
    if filters is not None:
        flat = ("hidden_sizes", "omega_scale", "activation", "tau_e_conditioned")
        if any(parameters[key] != DEFAULT_PARAMETERS[key] for key in flat):
            raise ValueError("filters replaces hidden_sizes, omega_scale, activation "
                             "and tau_e_conditioned; leave them at their defaults")
        parameters = {"filters": filters, **{key: parameters[key]
                      for key in ("epochs", "learning_rate", "seed")}}
    preparation = {
        "data_dir": data_dir, "subjects": subjects,
        "frequencies_hz": frequencies_hz, "preprocessing_id": preprocessing_id,
    }
    parameters, protocol = validate_run_inputs(
        parameters, preparation, cache_source, protocol,
        training_runs_path=training_runs_path,
    )
    run_dir, config = initialize_run(run_dir, parameters, protocol, cache_source)
    with run_log(run_dir):
        try:
            print(f"Run folder: {run_dir}", flush=True)
            # Prepare fixed subject inputs, then run the requested evaluation.
            cache = prepare_run_cache(run_dir, config, preparation, cache_source)
            started = time.perf_counter()
            if protocol is None:
                print(f"Prepared {config['n_subjects']} subjects; starting LOOCV", flush=True)
                results = run_loocv(
                    cache, run_dir / "results.pt", checkpoint_dir=run_dir / "checkpoints", **parameters,
                )
            else:
                print(f"Prepared {config['n_subjects']} subjects; starting nested cross-validation", flush=True)
                results = nested_cross_validate(
                    cache, run_dir, protocol, source_sha256=config["source_sha256"],
                    cache_sha256=config["cache_sha256"],
                    candidate_execution_order=protocol.get("candidate_execution_order"),
                )
            # Verify saved results and generate the tables, figures, and report.
            record_training_complete(run_dir, config, started)
            started = time.perf_counter()
            analyze_run(run_dir)
            record_run_complete(run_dir, config, started, results)
            print(f"Complete: {run_dir}", flush=True)
        except Exception as error:
            record_run_failure(run_dir, config, error)
            raise
    return run_dir


def run_experiments(config_path=None, *, results_root=None):
    """Read a batch, check each entry, and run only missing experiments."""
    root = (Path(results_root) if results_root is not None else RESULTS).resolve()
    completed, seen = [], set()
    for experiment in load_training_runs(config_path):
        directory = queue_run_directory(experiment, root, seen)
        arguments = queue_run_arguments(experiment, directory, config_path)
        if completed_run_matches(directory, arguments):
            print(f"Skipping completed run: {directory.relative_to(root)}", flush=True)
        else:
            run_experiment(directory, **arguments)
        completed.append(directory)
    return completed


def main(argv=None):
    """Run an explicit nested protocol, or a fixed batch (default configs/mlp_runs.json)."""
    arguments = parse_run_arguments(argv)
    if arguments.protocol is None:
        return run_experiments() if arguments.queue is None else run_experiments(arguments.queue)
    return run_experiment(
        arguments.run_dir, cache_source=arguments.cache_source,
        protocol=load_nested_protocol(arguments.protocol),
        training_runs_path=arguments.training_runs_path,
    )


if __name__ == "__main__":
    main()

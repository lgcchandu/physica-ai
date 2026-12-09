"""Command-line execution of the PhysicaAI P02 experiment."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from experiments.p02_execution import (
    ROOT,
    EXPECTED_WORKLOADS,
    create_experiment_protocols,
    validate_workload,
    execute_p02,
)

from experiments.p02_artifacts import (
    P02ArtifactStore,
    create_artifact_manifest,
    verify_artifact_manifest,
    file_sha256,
    write_json,
)

from experiments.plot_p02_results import (
    generate_p02_figures,
)


def read_json(path):

    return json.loads(
        Path(path).read_text(
            encoding="utf-8"
        )
    )


def git_command(*arguments):

    return subprocess.check_output(
        ["git", *arguments],
        cwd=ROOT,
        text=True,
        stderr=subprocess.DEVNULL,
    ).strip()


def collect_environment():
    """Capture the actual execution environment."""

    packages = (
        "numpy",
        "scipy",
        "scikit-rf",
        "scikit-learn",
        "matplotlib",
        "pandas",
        "torch",
        "pytest",
    )

    versions = {}

    for package in packages:

        try:
            versions[package] = (
                importlib.metadata.version(package)
            )

        except importlib.metadata.PackageNotFoundError:
            versions[package] = None

    try:
        git_commit = git_command(
            "rev-parse",
            "HEAD",
        )

        git_dirty = bool(
            git_command(
                "status",
                "--porcelain",
                "--untracked-files=no",
            )
        )

    except (
        subprocess.CalledProcessError,
        FileNotFoundError,
    ):
        git_commit = None
        git_dirty = None

    return {
        "experiment_id": "P02",
        "recorded_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "git_commit": git_commit,
        "git_tracked_files_dirty": git_dirty,
        "dependencies": versions,
        "thread_environment": {
            name: os.environ.get(name)
            for name in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "PYTHONHASHSEED",
            )
        },
    }


def require_equal(name, actual, expected):
    """Reject experimental configuration mismatches."""

    if actual != expected:
        raise ValueError(
            f"Configuration mismatch for {name}: "
            f"{actual!r} != {expected!r}"
        )


def resolve_expected_configuration(
    configuration,
    mode,
):
    """Resolve pilot overrides without modifying source JSON."""

    sampling = configuration[
        "sampling_comparison"
    ]

    frequency = configuration[
        "frequency_convergence"
    ]

    sensitivity = configuration[
        "parameter_sensitivity"
    ]

    pilot = configuration["pilot"]

    resolved = {
        "methods": list(sampling["methods"]),
        "sample_budgets": list(
            sampling["sample_budgets"]
        ),
        "sampling_seeds": list(
            sampling["seeds"]
        ),
        "dimensions": sampling["dimensions"],
        "scramble": sampling["scramble"],
        "coverage_probe_count": sampling[
            "coverage_probe_count"
        ],
        "coverage_probe_seed": sampling[
            "coverage_probe_seed"
        ],
        "coverage_probe_method": sampling[
            "coverage_probe_method"
        ],
        "frequency_budgets": list(
            frequency["frequency_points"]
        ),
        "reference_frequency_points": frequency[
            "reference_frequency_points"
        ],
        "frequency_seeds": list(
            frequency["seeds"]
        ),
        "frequency_design_count_per_seed": frequency[
            "design_count_per_seed"
        ],
        "frequency_topologies": list(
            frequency["topologies"]
        ),
        "sensitivity_seeds": list(
            sensitivity["seeds"]
        ),
        "sensitivity_design_count_per_seed": sensitivity[
            "design_count_per_seed"
        ],
        "sensitivity_frequency_points": sensitivity[
            "frequency_points"
        ],
        "sensitivity_topologies": list(
            sensitivity["topologies"]
        ),
        "sensitivity_parameters": list(
            sensitivity["parameters"]
        ),
        "sensitivity_step_sizes": list(
            sensitivity["relative_step_sizes"]
        ),
        "sensitivity_reference_step_size": sensitivity[
            "reference_step_size"
        ],
    }

    if mode == "pilot":

        resolved.update(
            {
                "sample_budgets": list(
                    pilot["sample_budgets"]
                ),
                "sampling_seeds": list(
                    pilot["seeds"]
                ),
                "coverage_probe_count": pilot[
                    "coverage_probe_count"
                ],
                "frequency_budgets": list(
                    pilot["frequency_points"]
                ),
                "reference_frequency_points": pilot[
                    "reference_frequency_points"
                ],
                "frequency_seeds": list(
                    pilot["seeds"]
                ),
                "frequency_design_count_per_seed": pilot[
                    "design_count_per_seed"
                ],
                "sensitivity_seeds": list(
                    pilot["seeds"]
                ),
                "sensitivity_design_count_per_seed": pilot[
                    "design_count_per_seed"
                ],
                "sensitivity_frequency_points": pilot[
                    "sensitivity_frequency_points"
                ],
            }
        )

    return resolved


def validate_source_configuration(
    configuration,
    mode,
):
    """Validate configured study identity and sampling workload."""

    require_equal(
        "experiment_id",
        configuration["experiment_id"],
        "P02",
    )

    require_equal(
        "measurement_type",
        configuration["measurement_type"],
        "numerical_simulation",
    )

    for study in (
        "sampling_comparison",
        "frequency_convergence",
        "parameter_sensitivity",
    ):
        require_equal(
            f"{study}.enabled",
            configuration[study]["enabled"],
            True,
        )

    require_equal(
        "modify_frozen_benchmark",
        configuration["reproducibility"][
            "modify_frozen_benchmark"
        ],
        False,
    )

    expected = resolve_expected_configuration(
        configuration,
        mode,
    )

    protocols = create_experiment_protocols(
        mode
    )

    workload = validate_workload(
        mode,
        protocols,
    )

    sampling = protocols["sampling"]

    require_equal(
        "sampling.methods",
        list(sampling.methods),
        expected["methods"],
    )

    require_equal(
        "sampling.budgets",
        list(sampling.budgets),
        expected["sample_budgets"],
    )

    require_equal(
        "sampling.seeds",
        list(sampling.seeds),
        expected["sampling_seeds"],
    )

    require_equal(
        "sampling.dimensions",
        sampling.dimensions,
        expected["dimensions"],
    )

    require_equal(
        "sampling.scramble",
        sampling.scramble,
        expected["scramble"],
    )

    require_equal(
        "coverage_probe_count",
        expected["coverage_probe_count"],
        EXPECTED_WORKLOADS[mode][
            "coverage_probe_count"
        ],
    )

    require_equal(
        "coverage_probe_seed",
        expected["coverage_probe_seed"],
        2026,
    )

    require_equal(
        "coverage_probe_method",
        expected["coverage_probe_method"],
        "sobol",
    )

    return expected, workload


def validate_executed_configuration(
    result,
    expected,
):
    """Compare actual experimental records with configured settings."""

    sampling = result["sampling"]["results"]

    frequency = result[
        "frequency_convergence"
    ]["records"]

    sensitivity = result[
        "parameter_sensitivity"
    ]["records"]

    def require_values(name, actual, wanted):

        require_equal(
            name,
            sorted(set(actual)),
            sorted(set(wanted)),
        )

    require_values(
        "executed_sampling_methods",
        [
            record["configuration"]["method"]
            for record in sampling
        ],
        expected["methods"],
    )

    require_values(
        "executed_sampling_budgets",
        [
            record["configuration"]["sample_count"]
            for record in sampling
        ],
        expected["sample_budgets"],
    )

    require_values(
        "executed_sampling_seeds",
        [
            record["configuration"]["seed"]
            for record in sampling
        ],
        expected["sampling_seeds"],
    )

    for record in sampling:

        probes = record[
            "coverage_probe_coordinates"
        ]

        require_equal(
            "coverage_probe_shape",
            tuple(probes.shape),
            (
                expected["coverage_probe_count"],
                expected["dimensions"],
            ),
        )

    require_values(
        "executed_frequency_budgets",
        [
            record["frequency_points"]
            for record in frequency
        ],
        expected["frequency_budgets"],
    )

    require_values(
        "executed_reference_frequency_points",
        [
            record["reference_frequency_points"]
            for record in frequency
        ],
        [expected["reference_frequency_points"]],
    )

    require_values(
        "executed_frequency_seeds",
        [
            record["seed"]
            for record in frequency
        ],
        expected["frequency_seeds"],
    )

    require_values(
        "executed_frequency_topologies",
        [
            record["topology"]
            for record in frequency
        ],
        expected["frequency_topologies"],
    )

    require_values(
        "executed_sensitivity_seeds",
        [
            record["seed"]
            for record in sensitivity
        ],
        expected["sensitivity_seeds"],
    )

    require_values(
        "executed_sensitivity_topologies",
        [
            record["topology"]
            for record in sensitivity
        ],
        expected["sensitivity_topologies"],
    )

    require_values(
        "executed_sensitivity_parameters",
        [
            record["parameter_name"]
            for record in sensitivity
        ],
        expected["sensitivity_parameters"],
    )

    require_values(
        "executed_sensitivity_steps",
        [
            record["step_size"]
            for record in sensitivity
        ],
        expected["sensitivity_step_sizes"],
    )

    require_values(
        "executed_sensitivity_reference_step",
        [
            record["reference_step_size"]
            for record in sensitivity
        ],
        [expected["sensitivity_reference_step_size"]],
    )

    require_values(
        "executed_sensitivity_frequency_points",
        [
            record["frequency_points"]
            for record in sensitivity
        ],
        [expected["sensitivity_frequency_points"]],
    )

    for name, records, seeds, design_count in (
        (
            "frequency",
            frequency,
            expected["frequency_seeds"],
            expected["frequency_design_count_per_seed"],
        ),
        (
            "sensitivity",
            sensitivity,
            expected["sensitivity_seeds"],
            expected["sensitivity_design_count_per_seed"],
        ),
    ):

        for seed in seeds:

            design_ids = {
                record["design_id"]
                for record in records
                if record["seed"] == seed
            }

            require_equal(
                f"{name}.seed_{seed}.design_count",
                len(design_ids),
                design_count,
            )

    return {
        "passed": True,
        "sampling_configuration_checked": True,
        "frequency_record_configuration_checked": True,
        "sensitivity_record_configuration_checked": True,
        "scope": (
            "Configured budgets, methods, seeds, "
            "topologies, parameter names, design counts, "
            "reference sizes and derivative steps."
        ),
    }


def run_experiment(
    mode,
    output_dir,
    configuration_path,
):
    """Execute, serialize and fingerprint the P02 study."""

    configuration_path = Path(
        configuration_path
    ).resolve()

    configuration = read_json(
        configuration_path
    )

    expected, workload = (
        validate_source_configuration(
            configuration,
            mode,
        )
    )

    dataset_config_path = (
        ROOT
        / configuration["base_dataset_config"]
    ).resolve()

    dataset_configuration = read_json(
        dataset_config_path
    )

    source_hashes = {
        "study_configuration_sha256": file_sha256(
            configuration_path
        ),
        "dataset_configuration_sha256": file_sha256(
            dataset_config_path
        ),
    }

    environment = collect_environment()

    if mode == "full":

        if environment["git_commit"] is None:
            raise RuntimeError(
                "Full experiment requires a recorded Git commit"
            )

        if environment["git_tracked_files_dirty"]:
            raise RuntimeError(
                "Full experiment requires clean tracked source files"
            )

    store = P02ArtifactStore(
        output_dir
    )

    output_dir = store.root

    write_json(
        output_dir / "configuration.json",
        {
            "experiment_id": "P02",
            "mode": mode,
            "source_configuration": configuration,
            "base_dataset_configuration": (
                dataset_configuration
            ),
            "source_configuration_hashes": source_hashes,
            "resolved_configuration": expected,
            "planned_workload": workload,
        },
    )

    write_json(
        output_dir / "environment.json",
        environment,
    )

    result = execute_p02(
        mode=mode,
        artifact_sink=store,
        dataset_config_path=dataset_config_path,
    )

    configuration_validation = (
        validate_executed_configuration(
            result,
            expected,
        )
    )

    write_json(
        output_dir / "statistical_report.json",
        result["statistics"],
    )

    write_json(
        output_dir / "validation.json",
        {
            "configuration_validation": (
                configuration_validation
            ),
            "matched_sampling_budgets": result[
                "sampling"
            ]["matched_budget_validation"],
            "sobol_prefix_validation": result[
                "sampling"
            ]["sobol_prefix_validation"],
            "frequency_validation": result[
                "frequency_convergence"
            ]["validation"],
            "sensitivity_validation": result[
                "parameter_sensitivity"
            ]["validation"],
            "cross_study_design_validation": result[
                "summary"
            ]["cross_study_design_validation"],
        },
    )

    print(
        "Generating P02 research figures...",
        flush=True,
    )

    figure_manifest = generate_p02_figures(
        result["statistics"],
        output_dir / "figures",
    )

    require_equal(
        "figure_count",
        figure_manifest["figure_count"],
        6,
    )

    require_equal(
        "figure_file_count",
        figure_manifest["file_count"],
        12,
    )

    require_equal(
        "unchanged_study_configuration",
        file_sha256(configuration_path),
        source_hashes[
            "study_configuration_sha256"
        ],
    )

    require_equal(
        "unchanged_dataset_configuration",
        file_sha256(dataset_config_path),
        source_hashes[
            "dataset_configuration_sha256"
        ],
    )

    summary = dict(
        result["summary"]
    )

    summary.update(
        {
            "git_commit": environment["git_commit"],
            "configuration_validation_passed": True,
            "source_configurations_unchanged": True,
            "artifact_storage": store.summary(),
            "figure_count": figure_manifest[
                "figure_count"
            ],
            "figure_file_count": figure_manifest[
                "file_count"
            ],
            "execution_completed": True,
        }
    )

    write_json(
        output_dir / "summary.json",
        summary,
    )

    print(
        "Creating SHA-256 artifact manifest...",
        flush=True,
    )

    manifest = create_artifact_manifest(
        output_dir
    )

    verification = verify_artifact_manifest(
        output_dir
    )

    print(
        json.dumps(
            {
                "experiment_id": "P02",
                "mode": mode,
                "execution_completed": True,
                "primary_comparisons": summary[
                    "total_primary_configurations_and_comparisons"
                ],
                "paired_metric_comparisons": summary[
                    "paired_metric_comparison_count"
                ],
                "artifact_record_count": summary[
                    "artifact_storage"
                ]["record_count"],
                "figure_count": summary["figure_count"],
                "manifest_file_count": manifest[
                    "file_count"
                ],
                "manifest_verification": verification,
            },
            indent=2,
            allow_nan=False,
        ),
        flush=True,
    )

    return summary


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Execute the PhysicaAI P02 "
            "sampling and numerical sensitivity study"
        )
    )

    parser.add_argument(
        "--mode",
        choices=("pilot", "full"),
        default="pilot",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--configuration",
        type=Path,
        default=(
            ROOT / "configs/rf_sampling_study.json"
        ),
    )

    arguments = parser.parse_args()

    run_experiment(
        mode=arguments.mode,
        output_dir=arguments.output_dir,
        configuration_path=arguments.configuration,
    )


if __name__ == "__main__":
    main()

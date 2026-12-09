"""Independent artifact verification for PhysicaAI P02."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from scipy.spatial import cKDTree
from scipy.stats import qmc

from experiments.p02_artifacts import (
    load_record,
    verify_artifact_manifest,
    write_json,
)

from experiments.sampling_study import (
    sampling_fingerprint,
)


EXPECTED_WORKLOADS = {
    "pilot": {
        "sampling": 12,
        "sample_instances": 1152,
        "frequency": 36,
        "sensitivity": 108,
        "probes": 1024,
        "designs": 4,
    },
    "full": {
        "sampling": 105,
        "sample_instances": 121920,
        "frequency": 1680,
        "sensitivity": 2160,
        "probes": 16384,
        "designs": 80,
    },
}

ABSOLUTE_TOLERANCE = 1e-12

RELATIVE_TOLERANCE = 1e-10


def read_json(path):
    """Read a JSON artifact."""

    return json.loads(
        Path(path).read_text(
            encoding="utf-8"
        )
    )


def require(condition, message):
    """Raise an explicit verification error."""

    if not condition:
        raise ValueError(message)


def require_close(name, observed, expected):
    """Compare recorded and independently computed metrics."""

    require(
        np.isfinite(observed),
        f"Nonfinite recorded metric: {name}",
    )

    require(
        np.isfinite(expected),
        f"Nonfinite recomputed metric: {name}",
    )

    require(
        np.isclose(
            observed,
            expected,
            atol=ABSOLUTE_TOLERANCE,
            rtol=RELATIVE_TOLERANCE,
        ),
        (
            f"Metric mismatch for {name}: "
            f"{observed} != {expected}"
        ),
    )


def validate_coordinates(
    coordinates,
    expected_shape,
):
    """Verify normalized numerical coordinates."""

    coordinates = np.asarray(
        coordinates
    )

    require(
        coordinates.shape == expected_shape,
        "Unexpected coordinate shape",
    )

    require(
        coordinates.dtype.kind == "f",
        "Coordinates must use floating-point values",
    )

    require(
        np.all(np.isfinite(coordinates)),
        "Nonfinite coordinates detected",
    )

    require(
        np.all(coordinates >= 0.0)
        and np.all(coordinates <= 1.0),
        "Coordinates outside the unit hypercube",
    )

    require(
        np.unique(
            coordinates,
            axis=0,
        ).shape[0] == coordinates.shape[0],
        "Duplicate coordinates detected",
    )

    return coordinates


def verify_sampling_record(
    result,
    expected_probe_count,
):
    """Recompute sampling metrics from saved coordinates."""

    configuration = result["configuration"]

    count = configuration["sample_count"]

    dimensions = configuration["dimensions"]

    samples = validate_coordinates(
        result["unit_samples"],
        (count, dimensions),
    )

    probes = validate_coordinates(
        result["coverage_probe_coordinates"],
        (expected_probe_count, dimensions),
    )

    require(
        sampling_fingerprint(samples)
        == result["unit_samples_sha256"],
        "Sampling coordinate fingerprint mismatch",
    )

    require(
        sampling_fingerprint(probes)
        == result["coverage_probe_sha256"],
        "Coverage probe fingerprint mismatch",
    )

    quality = result["sampling_quality"]

    discrepancy_methods = {
        "centered_discrepancy": "CD",
        "wrap_around_discrepancy": "WD",
        "mixture_discrepancy": "MD",
        "l2_star_discrepancy": "L2-star",
    }

    metric_checks = 0

    for name, method in discrepancy_methods.items():

        expected = qmc.discrepancy(
            samples,
            method=method,
            workers=1,
        )

        require_close(
            name,
            quality["discrepancy"][name],
            expected,
        )

        metric_checks += 1

    require_close(
        "base_centered_discrepancy",
        result["metrics"]["centered_discrepancy"],
        quality["discrepancy"][
            "centered_discrepancy"
        ],
    )

    metric_checks += 1

    # Independently reconstruct regular grid occupancy.

    for resolution, recorded in quality[
        "grid_coverage"
    ].items():

        bins = int(resolution)

        indices = np.floor(
            samples * bins
        ).astype(np.int64)

        indices = np.clip(
            indices,
            0,
            bins - 1,
        )

        flat_indices = np.ravel_multi_index(
            indices.T,
            (bins,) * dimensions,
        )

        cell_count = bins ** dimensions

        occupancy = np.bincount(
            flat_indices,
            minlength=cell_count,
        )

        occupied = np.count_nonzero(
            occupancy
        )

        require(
            int(occupancy.sum()) == count,
            "Grid sample conservation failed",
        )

        require(
            recorded["sample_count_preserved"],
            "Recorded grid conservation failed",
        )

        expected_metrics = {
            "coverage_ratio": (
                occupied / cell_count
            ),
            "empty_cell_ratio": (
                1.0 - occupied / cell_count
            ),
            "relative_coverage_efficiency": (
                occupied / min(count, cell_count)
            ),
            "occupancy_total_variation": (
                0.5 * np.sum(
                    np.abs(
                        occupancy / count
                        - 1.0 / cell_count
                    )
                )
            ),
        }

        for name, expected in expected_metrics.items():

            require_close(
                f"grid_{bins}.{name}",
                recorded[name],
                expected,
            )

            metric_checks += 1

    # Recompute nearest-neighbor and probe distances.

    tree = cKDTree(samples)

    distances, _ = tree.query(
        samples,
        k=2,
        workers=1,
    )

    nearest = distances[:, 1]

    probe_distances, _ = tree.query(
        probes,
        k=1,
        workers=1,
    )

    spatial = result["spatial_quality"]

    nearest_metrics = {
        "minimum_nearest_neighbor_distance": (
            np.min(nearest)
        ),
        "mean_nearest_neighbor_distance": (
            np.mean(nearest)
        ),
        "nearest_neighbor_distance_std": (
            np.std(nearest, ddof=0)
        ),
        "nearest_neighbor_distance_cv": (
            np.std(nearest, ddof=0)
            / np.mean(nearest)
        ),
    }

    for name, expected in nearest_metrics.items():

        require_close(
            name,
            spatial["nearest_neighbor"][name],
            expected,
        )

        metric_checks += 1

    probe_metrics = {
        "mean_probe_distance": (
            np.mean(probe_distances)
        ),
        "maximum_probe_distance": (
            np.max(probe_distances)
        ),
        "p95_probe_distance": (
            np.percentile(probe_distances, 95)
        ),
    }

    for name, expected in probe_metrics.items():

        require_close(
            name,
            spatial["probe_coverage"][name],
            expected,
        )

        metric_checks += 1

    # Verify marginal stratification independently.

    strata = np.floor(
        samples * count
    ).astype(np.int64)

    strata = np.clip(
        strata,
        0,
        count - 1,
    )

    errors = []

    for dimension in range(dimensions):

        occupancy = np.bincount(
            strata[:, dimension],
            minlength=count,
        )

        errors.append(
            np.mean(
                np.abs(occupancy - 1)
            )
        )

    stratification_error = float(
        np.mean(errors)
    )

    require_close(
        "marginal_stratification_error",
        result["metrics"][
            "marginal_stratification_error"
        ],
        stratification_error,
    )

    metric_checks += 1

    if configuration["method"] == "latin_hypercube":

        require(
            stratification_error == 0.0,
            "Latin hypercube stratification failed",
        )

    return {
        "run_id": configuration["run_id"],
        "method": configuration["method"],
        "sample_count": count,
        "seed": configuration["seed"],
        "metric_checks": metric_checks,
        "probe_sha256": result[
            "coverage_probe_sha256"
        ],
        "passed": True,
    }


def load_study_records(
    root,
    study,
    inventory,
):
    """Reload every numerical artifact for a study."""

    entries = [
        entry
        for entry in inventory
        if entry["study"] == study
    ]

    entries.sort(
        key=lambda entry: entry["index"]
    )

    require(
        [entry["index"] for entry in entries]
        == list(range(len(entries))),
        f"Noncontiguous artifact indices: {study}",
    )

    results = []

    for entry in entries:

        expected_directory = (
            f"{study}/{entry['index']:06d}"
        )

        require(
            entry["directory"] == expected_directory,
            "Unexpected artifact directory",
        )

        directory = root / expected_directory

        metadata = read_json(
            directory / "metadata.json"
        )

        require(
            metadata["array_count"]
            == entry["array_count"],
            "Array inventory mismatch",
        )

        require(
            metadata["raw_array_bytes"]
            == entry["raw_array_bytes"],
            "Raw array byte count mismatch",
        )

        require(
            metadata["arrays_file_bytes"]
            == entry["serialized_array_bytes"],
            "Serialized array byte count mismatch",
        )

        results.append(
            load_record(directory)
        )

    return results


def verify_sampling_study(
    results,
    configuration,
    expected,
):
    """Check matched budgets and shared probes."""

    require(
        len(results) == expected["sampling"],
        "Unexpected sampling configuration count",
    )

    expected_keys = {
        (method, budget, seed)
        for method in configuration["methods"]
        for budget in configuration["sample_budgets"]
        for seed in configuration["sampling_seeds"]
    }

    observed_keys = set()

    checks = []

    shared_probes = None

    sobol_samples = {}

    total_samples = 0

    for result in results:

        run = result["configuration"]

        key = (
            run["method"],
            run["sample_count"],
            run["seed"],
        )

        require(
            key not in observed_keys,
            "Duplicate sampling configuration",
        )

        observed_keys.add(key)

        require(
            run["dimensions"]
            == configuration["dimensions"],
            "Unexpected sampling dimensions",
        )

        require(
            run["scramble"]
            == configuration["scramble"],
            "Unexpected scrambling configuration",
        )

        check = verify_sampling_record(
            result,
            expected["probes"],
        )

        checks.append(check)

        total_samples += run["sample_count"]

        probes = result[
            "coverage_probe_coordinates"
        ]

        if shared_probes is None:

            shared_probes = probes

        else:

            require(
                np.array_equal(
                    shared_probes,
                    probes,
                ),
                "Coverage probes are not identical",
            )

        if run["method"] == "sobol":

            sobol_samples[
                (
                    run["seed"],
                    run["sample_count"],
                )
            ] = result["unit_samples"]

    require(
        observed_keys == expected_keys,
        "Sampling factorial coverage mismatch",
    )

    require(
        total_samples == expected["sample_instances"],
        "Unexpected sampling point count",
    )

    prefix_checks = 0

    budgets = sorted(
        configuration["sample_budgets"]
    )

    for seed in configuration["sampling_seeds"]:

        for smaller, larger in zip(
            budgets[:-1],
            budgets[1:],
        ):

            if (
                (seed, smaller) not in sobol_samples
                or (seed, larger) not in sobol_samples
            ):
                continue

            require(
                np.array_equal(
                    sobol_samples[(seed, smaller)],
                    sobol_samples[(seed, larger)][:smaller],
                ),
                "Sobol nested prefix mismatch",
            )

            prefix_checks += 1

    return {
        "passed": True,
        "configuration_count": len(results),
        "sample_instances": total_samples,
        "shared_probe_count": len(shared_probes),
        "shared_probe_sha256": (
            sampling_fingerprint(shared_probes)
        ),
        "sobol_prefix_checks": prefix_checks,
        "recomputed_metric_checks": sum(
            check["metric_checks"]
            for check in checks
        ),
        "records": checks,
    }


def flatten_records(results):
    """Extract comparison records from saved study groups."""

    records = []

    for result in results:

        records.extend(
            result["records"]
        )

    return records


def verify_numerical_studies(
    frequency_results,
    sensitivity_results,
    configuration,
    expected,
):
    """Verify comparison coverage and matched physical designs."""

    frequency = flatten_records(
        frequency_results
    )

    sensitivity = flatten_records(
        sensitivity_results
    )

    require(
        len(frequency) == expected["frequency"],
        "Frequency comparison count mismatch",
    )

    require(
        len(sensitivity) == expected["sensitivity"],
        "Sensitivity comparison count mismatch",
    )

    def collect_designs(records):

        designs = {}

        for record in records:

            key = (
                record["seed"],
                record["design_id"],
            )

            parameters = record["parameters"]

            require(
                set(parameters)
                == set(
                    configuration[
                        "sensitivity_parameters"
                    ]
                ),
                "Unexpected physical parameter names",
            )

            require(
                all(
                    np.isfinite(value)
                    and value > 0.0
                    for value in parameters.values()
                ),
                "Invalid physical parameter values",
            )

            identity = (
                parameters,
                record["effective_sampling_seed"],
            )

            if key in designs:

                require(
                    designs[key] == identity,
                    "Inconsistent matched design",
                )

            else:

                designs[key] = identity

        return designs

    frequency_designs = collect_designs(
        frequency
    )

    sensitivity_designs = collect_designs(
        sensitivity
    )

    require(
        frequency_designs == sensitivity_designs,
        "Cross-study physical design mismatch",
    )

    require(
        len(frequency_designs) == expected["designs"],
        "Unexpected matched design count",
    )

    expected_frequency_keys = {
        (seed, design_id, topology, points)
        for seed, design_id in frequency_designs
        for topology in configuration[
            "frequency_topologies"
        ]
        for points in configuration[
            "frequency_budgets"
        ]
    }

    observed_frequency_keys = set()

    for record in frequency:

        key = (
            record["seed"],
            record["design_id"],
            record["topology"],
            record["frequency_points"],
        )

        require(
            key not in observed_frequency_keys,
            "Duplicate frequency comparison",
        )

        observed_frequency_keys.add(key)

        require(
            record["reference_frequency_points"]
            == configuration[
                "reference_frequency_points"
            ],
            "Reference frequency resolution mismatch",
        )

    require(
        observed_frequency_keys
        == expected_frequency_keys,
        "Incomplete frequency factorial coverage",
    )

    expected_sensitivity_keys = {
        (
            seed,
            design_id,
            topology,
            parameter,
            step,
        )
        for seed, design_id in sensitivity_designs
        for topology in configuration[
            "sensitivity_topologies"
        ]
        for parameter in configuration[
            "sensitivity_parameters"
        ]
        for step in configuration[
            "sensitivity_step_sizes"
        ]
    }

    observed_sensitivity_keys = set()

    for record in sensitivity:

        key = (
            record["seed"],
            record["design_id"],
            record["topology"],
            record["parameter_name"],
            record["step_size"],
        )

        require(
            key not in observed_sensitivity_keys,
            "Duplicate sensitivity comparison",
        )

        observed_sensitivity_keys.add(key)

        require(
            record["reference_step_size"]
            == configuration[
                "sensitivity_reference_step_size"
            ],
            "Reference derivative step mismatch",
        )

        require(
            record["frequency_points"]
            == configuration[
                "sensitivity_frequency_points"
            ],
            "Sensitivity frequency resolution mismatch",
        )

    require(
        observed_sensitivity_keys
        == expected_sensitivity_keys,
        "Incomplete sensitivity factorial coverage",
    )

    return {
        "passed": True,
        "frequency_comparisons": len(frequency),
        "sensitivity_comparisons": len(sensitivity),
        "matched_design_count": len(frequency_designs),
        "frequency_factorial_coverage_passed": True,
        "sensitivity_factorial_coverage_passed": True,
        "independent_solver_reexecution": False,
        "independent_derivative_recomputation": False,
    }


def verify_figures(root):
    """Verify PNG and PDF figure pairs."""

    directory = root / "figures"

    png_files = sorted(
        directory.rglob("*.png")
    )

    pdf_files = sorted(
        directory.rglob("*.pdf")
    )

    require(
        len(png_files) == 6,
        "Unexpected PNG figure count",
    )

    require(
        len(pdf_files) == 6,
        "Unexpected PDF figure count",
    )

    png_names = {
        path.relative_to(directory).with_suffix("")
        for path in png_files
    }

    pdf_names = {
        path.relative_to(directory).with_suffix("")
        for path in pdf_files
    }

    require(
        png_names == pdf_names,
        "PNG and PDF figure names do not match",
    )

    for path in png_files:

        with path.open("rb") as handle:

            require(
                handle.read(8)
                == b"\x89PNG\r\n\x1a\n",
                f"Invalid PNG signature: {path.name}",
            )

    for path in pdf_files:

        with path.open("rb") as handle:

            require(
                handle.read(5) == b"%PDF-",
                f"Invalid PDF signature: {path.name}",
            )

    return {
        "passed": True,
        "figure_count": 6,
        "figure_file_count": 12,
        "visual_inspection_performed": False,
    }


def verify_experiment(root):
    """Verify the complete P02 artifact directory."""

    root = Path(root)

    print(
        "Verifying artifact fingerprints...",
        flush=True,
    )

    manifest_verification = (
        verify_artifact_manifest(root)
    )

    summary = read_json(
        root / "summary.json"
    )

    configuration = read_json(
        root / "configuration.json"
    )

    environment = read_json(
        root / "environment.json"
    )

    statistics = read_json(
        root / "statistical_report.json"
    )

    validation = read_json(
        root / "validation.json"
    )

    mode = summary["mode"]

    require(
        mode in EXPECTED_WORKLOADS,
        "Unsupported experiment mode",
    )

    expected = EXPECTED_WORKLOADS[mode]

    require(
        summary["experiment_id"] == "P02"
        and configuration["experiment_id"] == "P02",
        "Experiment identity mismatch",
    )

    require(
        configuration["mode"] == mode,
        "Experiment mode mismatch",
    )

    require(
        summary["execution_completed"],
        "Experiment did not complete",
    )

    require(
        summary["configuration_validation_passed"],
        "Configuration validation failed",
    )

    require(
        summary["source_configurations_unchanged"],
        "Source configurations changed",
    )

    require(
        validation["configuration_validation"]["passed"],
        "Recorded configuration checks failed",
    )

    require(
        summary["git_commit"]
        == environment["git_commit"],
        "Recorded Git commit mismatch",
    )

    if mode == "full":

        require(
            isinstance(environment["git_commit"], str)
            and re.fullmatch(
                r"[0-9a-f]{40}",
                environment["git_commit"],
            ) is not None,
            "Invalid full-experiment Git commit",
        )

        require(
            environment["git_tracked_files_dirty"]
            is False,
            "Full experiment used dirty tracked files",
        )

    storage = summary["artifact_storage"]

    inventory = storage["records"]

    identities = {
        (entry["study"], entry["index"])
        for entry in inventory
    }

    require(
        len(identities) == len(inventory),
        "Duplicate artifact inventory entries",
    )

    require(
        len(inventory) == storage["record_count"],
        "Artifact record count mismatch",
    )

    require(
        {
            entry["study"]
            for entry in inventory
        }
        == {
            "sampling",
            "frequency_convergence",
            "parameter_sensitivity",
        },
        "Unexpected study inventory",
    )

    for field in (
        "array_count",
        "raw_array_bytes",
        "serialized_array_bytes",
    ):

        require(
            sum(
                entry[field]
                for entry in inventory
            ) == storage[field],
            f"Artifact storage total mismatch: {field}",
        )

    resolved = configuration[
        "resolved_configuration"
    ]

    print(
        "Recomputing sampling quality metrics...",
        flush=True,
    )

    sampling = load_study_records(
        root,
        "sampling",
        inventory,
    )

    sampling_verification = verify_sampling_study(
        sampling,
        resolved,
        expected,
    )

    require(
        sampling_verification["shared_probe_sha256"]
        == summary["coverage_probe_sha256"],
        "Summary coverage fingerprint mismatch",
    )

    del sampling

    print(
        "Verifying numerical study records...",
        flush=True,
    )

    frequency = load_study_records(
        root,
        "frequency_convergence",
        inventory,
    )

    sensitivity = load_study_records(
        root,
        "parameter_sensitivity",
        inventory,
    )

    numerical_verification = (
        verify_numerical_studies(
            frequency,
            sensitivity,
            resolved,
            expected,
        )
    )

    primary_count = (
        expected["sampling"]
        + expected["frequency"]
        + expected["sensitivity"]
    )

    require(
        summary[
            "total_primary_configurations_and_comparisons"
        ] == primary_count,
        "Primary workload summary mismatch",
    )

    require(
        statistics[
            "total_paired_metric_comparisons"
        ] == summary[
            "paired_metric_comparison_count"
        ],
        "Statistical comparison count mismatch",
    )

    figure_verification = verify_figures(root)

    return {
        "experiment_id": "P02",
        "mode": mode,
        "git_commit": environment["git_commit"],
        "all_implemented_checks_passed": True,
        "primary_configurations_and_comparisons": (
            primary_count
        ),
        "manifest_verification": (
            manifest_verification
        ),
        "sampling_verification": (
            sampling_verification
        ),
        "numerical_study_verification": (
            numerical_verification
        ),
        "figure_verification": (
            figure_verification
        ),
        "statistical_report_count_consistent": True,
        "statistical_metrics_independently_recomputed": (
            False
        ),
        "verification_scope": (
            "Artifact integrity, sampling metric "
            "recomputation, factorial coverage, "
            "matched designs and figure signatures."
        ),
    }


def main():

    parser = argparse.ArgumentParser(
        description="Verify PhysicaAI P02 artifacts"
    )

    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--report",
        type=Path,
        required=True,
    )

    arguments = parser.parse_args()

    root = arguments.input_dir.resolve()

    report_path = arguments.report.resolve()

    require(
        report_path != root
        and root not in report_path.parents,
        (
            "Verification report must be outside "
            "the fingerprinted artifact directory"
        ),
    )

    report = verify_experiment(root)

    write_json(
        report_path,
        report,
    )

    print(
        json.dumps(
            report,
            indent=2,
            allow_nan=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

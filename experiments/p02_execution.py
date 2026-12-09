"""Unified computational execution for PhysicaAI P02."""

from __future__ import annotations

import json
from pathlib import Path

from datasets.sampling import ParameterSpec

from experiments.spatial_sampling_protocol import iter_spatial_sampling_results

from experiments.sampling_protocol import (
    create_pilot_protocol,
    create_full_protocol,
    build_sampling_runs,
    validate_matched_budgets,
    verify_protocol_sobol_prefixes,
)

from experiments.frequency_convergence_study import (
    create_pilot_frequency_protocol,
    create_full_frequency_protocol,
    iter_frequency_convergence_results,
    validate_frequency_study_records,
)

from experiments.parameter_sensitivity_study import (
    create_pilot_sensitivity_protocol,
    create_full_sensitivity_protocol,
    iter_parameter_sensitivity_results,
    validate_sensitivity_study_records,
)

from experiments.p02_statistical_analysis import (
    analyze_p02_experiment,
    SAMPLING_METRICS,
)


EXPERIMENT_ID = "P02"

ROOT = Path(__file__).resolve().parents[1]

PARAMETER_NAMES = (
    "resistance_ohm",
    "inductance_h",
    "capacitance_f",
)

EXPECTED_WORKLOADS = {
    "pilot": {
        "sampling_configurations": 12,
        "sampling_point_instances": 1152,
        "frequency_comparisons": 36,
        "sensitivity_comparisons": 108,
        "coverage_probe_count": 1024,
    },
    "full": {
        "sampling_configurations": 105,
        "sampling_point_instances": 121920,
        "frequency_comparisons": 1680,
        "sensitivity_comparisons": 2160,
        "coverage_probe_count": 16384,
    },
}


def load_json(path):
    """Read a JSON configuration file."""

    with Path(path).open(
        "r",
        encoding="utf-8",
    ) as handle:
        return json.load(handle)


def load_parameter_specifications(
    dataset_config_path=None,
):
    """Use the frozen benchmark's physical parameter bounds."""

    if dataset_config_path is None:
        dataset_config_path = (
            ROOT / "configs/rf_dataset.json"
        )

    configuration = load_json(
        dataset_config_path
    )

    specifications = []

    for name in PARAMETER_NAMES:
        parameter = configuration[
            "parameters"
        ][name]

        specifications.append(
            ParameterSpec(
                name=name,
                minimum=parameter["minimum"],
                maximum=parameter["maximum"],
                scale=parameter["scale"],
                unit=parameter["unit"],
            )
        )

    return specifications


def create_experiment_protocols(mode):
    """Create the predefined pilot or full protocols."""

    if mode == "pilot":
        return {
            "sampling": create_pilot_protocol(),
            "frequency": (
                create_pilot_frequency_protocol()
            ),
            "sensitivity": (
                create_pilot_sensitivity_protocol()
            ),
        }

    if mode == "full":
        return {
            "sampling": create_full_protocol(),
            "frequency": (
                create_full_frequency_protocol()
            ),
            "sensitivity": (
                create_full_sensitivity_protocol()
            ),
        }

    raise ValueError(
        "Experiment mode must be pilot or full"
    )


def validate_workload(mode, protocols):
    """Reject unexpected experimental workload changes."""

    expected = EXPECTED_WORKLOADS[mode]

    sampling = protocols["sampling"]

    frequency = protocols["frequency"]

    sensitivity = protocols["sensitivity"]

    observed = {
        "sampling_configurations": (
            sampling.configuration_count
        ),
        "sampling_point_instances": (
            sampling.total_sample_instances
        ),
        "frequency_comparisons": (
            frequency.comparison_count
        ),
        "sensitivity_comparisons": (
            sensitivity.comparison_count
        ),
    }

    for name, value in observed.items():
        if value != expected[name]:
            raise ValueError(
                f"Unexpected workload for {name}: "
                f"{value} != {expected[name]}"
            )

    return observed


def execute_sampling_study(
    protocol,
    specifications,
    probe_count,
    probe_seed=2026,
):
    """Execute matched-budget spatial sampling."""

    configurations = build_sampling_runs(
        protocol
    )

    validation = validate_matched_budgets(
        protocol,
        configurations,
    )

    prefix_validation = (
        verify_protocol_sobol_prefixes(
            protocol
        )
    )

    results = list(
        iter_spatial_sampling_results(
            protocol,
            specifications=specifications,
            probe_count=probe_count,
            probe_seed=probe_seed,
        )
    )

    if len(results) != protocol.configuration_count:
        raise RuntimeError(
            "Incomplete sampling experiment"
        )

    expected_ids = {
        configuration.run_id
        for configuration in configurations
    }

    observed_ids = [
        result["configuration"]["run_id"]
        for result in results
    ]

    if (
        len(set(observed_ids)) != len(observed_ids)
        or set(observed_ids) != expected_ids
    ):
        raise RuntimeError(
            "Missing or duplicate sampling runs"
        )

    probe_fingerprints = {
        result["coverage_probe_sha256"]
        for result in results
    }

    if len(probe_fingerprints) != 1:
        raise RuntimeError(
            "Coverage probes are not shared"
        )

    return {
        "results": results,
        "matched_budget_validation": validation,
        "sobol_prefix_validation": prefix_validation,
        "configuration_count": len(results),
        "coverage_probe_sha256": next(
            iter(probe_fingerprints)
        ),
    }


def execute_frequency_study(
    protocol,
    specifications,
    artifact_sink=None,
):
    """Execute frequency-grid convergence experiments."""

    records = []

    result_count = 0

    for result in iter_frequency_convergence_results(
        protocol,
        specifications,
    ):
        if artifact_sink is not None:
            artifact_sink(
                "frequency_convergence",
                result_count,
                result,
            )

        records.extend(
            result["records"]
        )

        result_count += 1

    validation = validate_frequency_study_records(
        protocol,
        records,
    )

    if not validation["passed"]:
        raise RuntimeError(
            "Frequency study validation failed"
        )

    if len(records) != protocol.comparison_count:
        raise RuntimeError(
            "Incomplete frequency comparisons"
        )

    return {
        "records": records,
        "result_count": result_count,
        "comparison_count": len(records),
        "validation": validation,
    }


def execute_sensitivity_study(
    protocol,
    specifications,
    artifact_sink=None,
):
    """Execute logarithmic parameter sensitivity."""

    records = []

    result_count = 0

    for result in iter_parameter_sensitivity_results(
        protocol,
        specifications,
    ):
        if artifact_sink is not None:
            artifact_sink(
                "parameter_sensitivity",
                result_count,
                result,
            )

        records.extend(
            result["records"]
        )

        result_count += 1

    validation = validate_sensitivity_study_records(
        protocol,
        records,
    )

    if not validation["passed"]:
        raise RuntimeError(
            "Sensitivity study validation failed"
        )

    if len(records) != protocol.comparison_count:
        raise RuntimeError(
            "Incomplete sensitivity comparisons"
        )

    return {
        "records": records,
        "result_count": result_count,
        "comparison_count": len(records),
        "validation": validation,
    }


def validate_cross_study_designs(
    frequency_records,
    sensitivity_records,
):
    """Verify that both numerical studies share physical designs."""

    def build_design_mapping(records):
        mapping = {}

        for record in records:
            key = (
                record["seed"],
                record["design_id"],
            )

            value = (
                record["parameters"],
                record["effective_sampling_seed"],
            )

            if key in mapping:
                if mapping[key] != value:
                    raise ValueError(
                        "Inconsistent diagnostic design"
                    )
            else:
                mapping[key] = value

        return mapping

    frequency_designs = build_design_mapping(
        frequency_records
    )

    sensitivity_designs = build_design_mapping(
        sensitivity_records
    )

    if frequency_designs != sensitivity_designs:
        raise ValueError(
            "Frequency and sensitivity designs differ"
        )

    return {
        "passed": True,
        "matched_design_count": len(
            frequency_designs
        ),
    }


def execute_p02(
    mode,
    artifact_sink,
    dataset_config_path=None,
):
    """Execute the complete P02 computational pipeline.

    The artifact sink is mandatory so that raw numerical
    results are not silently discarded.
    """

    if not callable(artifact_sink):
        raise TypeError(
            "A callable artifact sink is required"
        )

    protocols = create_experiment_protocols(
        mode
    )

    workload = validate_workload(
        mode,
        protocols,
    )

    specifications = load_parameter_specifications(
        dataset_config_path
    )

    expected = EXPECTED_WORKLOADS[mode]

    print(
        f"Starting P02 {mode} experiment",
        flush=True,
    )

    print(
        "Executing sampling study...",
        flush=True,
    )

    sampling = execute_sampling_study(
        protocol=protocols["sampling"],
        specifications=specifications,
        probe_count=expected[
            "coverage_probe_count"
        ],
    )

    for index, result in enumerate(
        sampling["results"]
    ):
        artifact_sink(
            "sampling",
            index,
            result,
        )

    print(
        "Executing frequency convergence study...",
        flush=True,
    )

    frequency = execute_frequency_study(
        protocol=protocols["frequency"],
        specifications=specifications,
        artifact_sink=artifact_sink,
    )

    print(
        "Executing parameter sensitivity study...",
        flush=True,
    )

    sensitivity = execute_sensitivity_study(
        protocol=protocols["sensitivity"],
        specifications=specifications,
        artifact_sink=artifact_sink,
    )

    cross_study_validation = (
        validate_cross_study_designs(
            frequency["records"],
            sensitivity["records"],
        )
    )

    print(
        "Generating seed-level statistical report...",
        flush=True,
    )

    metric_directions = dict(
        SAMPLING_METRICS
    )

    metric_directions[
        "metrics.marginal_stratification_error"
    ] = True

    metric_directions[
        "sampling_quality.discrepancy.wrap_around_discrepancy"
    ] = True

    metric_directions[
        "sampling_quality.discrepancy.mixture_discrepancy"
    ] = True

    metric_directions[
        "sampling_quality.discrepancy.l2_star_discrepancy"
    ] = True

    statistics = analyze_p02_experiment(
        sampling_results=sampling["results"],
        frequency_records=frequency["records"],
        sensitivity_records=sensitivity["records"],
        sampling_metric_directions=metric_directions,
    )

    total_primary_comparisons = (
        sampling["configuration_count"]
        + frequency["comparison_count"]
        + sensitivity["comparison_count"]
    )

    summary = {
        "experiment_id": EXPERIMENT_ID,
        "mode": mode,
        "measurement_type": "numerical_simulation",
        "workload": workload,
        "total_primary_configurations_and_comparisons": (
            total_primary_comparisons
        ),
        "sampling_configuration_count": (
            sampling["configuration_count"]
        ),
        "frequency_comparison_count": (
            frequency["comparison_count"]
        ),
        "sensitivity_comparison_count": (
            sensitivity["comparison_count"]
        ),
        "coverage_probe_count": expected[
            "coverage_probe_count"
        ],
        "coverage_probe_sha256": sampling[
            "coverage_probe_sha256"
        ],
        "paired_metric_comparison_count": (
            statistics[
                "total_paired_metric_comparisons"
            ]
        ),
        "cross_study_design_validation": (
            cross_study_validation
        ),
        "computational_pipeline_completed": True,
    }

    return {
        "summary": summary,
        "statistics": statistics,
        "sampling": sampling,
        "frequency_convergence": frequency,
        "parameter_sensitivity": sensitivity,
    }

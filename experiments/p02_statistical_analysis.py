"""Statistical orchestration for PhysicaAI P02 experiments."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from itertools import combinations

from evaluation.statistical_analysis import (
    aggregate_seed_values,
    extract_nested_metric,
    observed_convergence_order,
    paired_seed_comparison,
    seed_value_mapping,
)


FREQUENCY_METRICS = (
    "maximum_absolute_error",
    "mean_absolute_error",
    "root_mean_squared_error",
    "relative_l2_error",
)

SENSITIVITY_METRICS = (
    "maximum_absolute_sensitivity",
    "mean_absolute_sensitivity",
    "root_mean_squared_sensitivity",
    "derivative_maximum_absolute_error",
    "derivative_mean_absolute_error",
    "derivative_root_mean_squared_error",
    "derivative_relative_l2_error",
)

SAMPLING_METRICS = {
    "metrics.centered_discrepancy": True,
    "metrics.duplicate_count": True,
    (
        "spatial_quality.nearest_neighbor."
        "minimum_nearest_neighbor_distance"
    ): False,
    (
        "spatial_quality.nearest_neighbor."
        "mean_nearest_neighbor_distance"
    ): False,
    (
        "spatial_quality.nearest_neighbor."
        "nearest_neighbor_distance_std"
    ): True,
    (
        "spatial_quality.nearest_neighbor."
        "nearest_neighbor_distance_cv"
    ): True,
    (
        "spatial_quality.probe_coverage."
        "mean_probe_distance"
    ): True,
    (
        "spatial_quality.probe_coverage."
        "maximum_probe_distance"
    ): True,
    (
        "spatial_quality.probe_coverage."
        "p95_probe_distance"
    ): True,
    "spatial_quality.approximate_mesh_ratio": True,
}


def normalize_sampling_record(
    result: Mapping,
) -> dict:
    """Extract statistical fields from a sampling result."""

    configuration = result["configuration"]

    return {
        "seed": configuration["seed"],
        "method": configuration["method"],
        "sample_count": (
            configuration["sample_count"]
        ),
        "dimensions": (
            configuration["dimensions"]
        ),
        "scramble": configuration["scramble"],
        "metrics": result["metrics"],
        "sampling_quality": (
            result["sampling_quality"]
        ),
        "spatial_quality": (
            result["spatial_quality"]
        ),
        "coverage_probe_sha256": (
            result["coverage_probe_sha256"]
        ),
    }


def group_records(
    records: Sequence[Mapping],
    fields: tuple[str, ...],
) -> dict:
    """Group experimental records by controlled conditions."""

    if not records:
        raise ValueError(
            "Experimental records cannot be empty"
        )

    groups = defaultdict(list)

    for record in records:

        key = tuple(
            record[field]
            for field in fields
        )

        groups[key].append(record)

    return dict(groups)


def validate_unique_records(
    records: Sequence[Mapping],
    fields: tuple[str, ...],
) -> None:
    """Reject duplicate experimental observations."""

    seen = set()

    for record in records:

        key = tuple(
            record[field]
            for field in fields
        )

        if key in seen:
            raise ValueError(
                f"Duplicate experimental record: {key}"
            )

        seen.add(key)


def validate_matched_observations(
    baseline: Sequence[Mapping],
    candidate: Sequence[Mapping],
    identity_fields: tuple[str, ...],
    matched_fields: tuple[str, ...] = (),
) -> None:
    """Ensure comparisons use the same experimental units."""

    validate_unique_records(
        baseline,
        identity_fields,
    )

    validate_unique_records(
        candidate,
        identity_fields,
    )

    def index(records):

        return {
            tuple(
                record[field]
                for field in identity_fields
            ): record
            for record in records
        }

    baseline_index = index(baseline)

    candidate_index = index(candidate)

    if set(baseline_index) != set(candidate_index):
        raise ValueError(
            "Experimental observations are not matched"
        )

    for key in baseline_index:

        for field in matched_fields:

            if (
                baseline_index[key][field]
                != candidate_index[key][field]
            ):
                raise ValueError(
                    f"Unmatched controlled field: {field}"
                )


def summarize_group(
    records: Sequence[Mapping],
    metric_paths: Sequence[str],
) -> dict:
    """Produce seed-level summaries for multiple metrics."""

    return {
        path: aggregate_seed_values(
            records,
            metric_path=path,
            aggregation="mean",
        )
        for path in metric_paths
    }


def compare_groups(
    baseline: Sequence[Mapping],
    candidate: Sequence[Mapping],
    metric_path: str,
    lower_is_better: bool,
    identity_fields: tuple[str, ...],
    matched_fields: tuple[str, ...] = (),
) -> dict:
    """Perform a controlled seed-level paired comparison."""

    validate_matched_observations(
        baseline=baseline,
        candidate=candidate,
        identity_fields=identity_fields,
        matched_fields=matched_fields,
    )

    baseline_summary = aggregate_seed_values(
        baseline,
        metric_path,
    )

    candidate_summary = aggregate_seed_values(
        candidate,
        metric_path,
    )

    comparison = paired_seed_comparison(
        baseline=seed_value_mapping(
            baseline_summary
        ),
        candidate=seed_value_mapping(
            candidate_summary
        ),
        lower_is_better=lower_is_better,
    )

    comparison["metric_path"] = metric_path

    comparison["matched_observations"] = True

    return comparison


def analyze_sampling_results(
    results: Sequence[Mapping],
    metric_directions: Mapping | None = None,
) -> dict:
    """Analyze matched-budget sampling experiments."""

    if metric_directions is None:
        metric_directions = SAMPLING_METRICS

    records = [
        normalize_sampling_record(result)
        for result in results
    ]

    validate_unique_records(
        records,
        (
            "seed",
            "method",
            "sample_count",
        ),
    )

    probe_fingerprints = {
        record["coverage_probe_sha256"]
        for record in records
    }

    if len(probe_fingerprints) != 1:
        raise ValueError(
            "Sampling comparisons require shared probes"
        )

    if len({
        record["dimensions"]
        for record in records
    }) != 1:
        raise ValueError(
            "Inconsistent sampling dimensions"
        )

    if len({
        record["scramble"]
        for record in records
    }) != 1:
        raise ValueError(
            "Inconsistent scrambling configuration"
        )

    groups = group_records(
        records,
        (
            "sample_count",
            "method",
        ),
    )

    budgets = sorted({
        record["sample_count"]
        for record in records
    })

    methods = sorted({
        record["method"]
        for record in records
    })

    seeds = {
        record["seed"]
        for record in records
    }

    summaries = []

    comparisons = []

    for budget in budgets:

        for method in methods:

            group = groups[
                (budget, method)
            ]

            if {
                record["seed"]
                for record in group
            } != seeds:
                raise ValueError(
                    "Incomplete matched sampling seeds"
                )

            summaries.append(
                {
                    "sample_count": budget,
                    "method": method,
                    "metrics": summarize_group(
                        group,
                        tuple(metric_directions),
                    ),
                }
            )

        if "uniform" not in methods:
            raise ValueError(
                "Uniform baseline is required"
            )

        method_pairs = [
            ("uniform", method)
            for method in methods
            if method != "uniform"
        ]

        method_pairs.extend(
            combinations(
                [
                    method
                    for method in methods
                    if method != "uniform"
                ],
                2,
            )
        )

        for baseline_method, candidate_method in (
            method_pairs
        ):

            for path, lower_is_better in (
                metric_directions.items()
            ):

                comparison = compare_groups(
                    baseline=groups[
                        (budget, baseline_method)
                    ],
                    candidate=groups[
                        (budget, candidate_method)
                    ],
                    metric_path=path,
                    lower_is_better=lower_is_better,
                    identity_fields=("seed",),
                    matched_fields=(
                        "dimensions",
                        "scramble",
                        "coverage_probe_sha256",
                    ),
                )

                comparison.update(
                    {
                        "sample_count": budget,
                        "baseline_method": (
                            baseline_method
                        ),
                        "candidate_method": (
                            candidate_method
                        ),
                    }
                )

                comparisons.append(comparison)

    return {
        "study": "sampling_comparison",
        "aggregation_unit": "seed",
        "record_count": len(records),
        "seeds": sorted(seeds),
        "methods": methods,
        "sample_budgets": budgets,
        "coverage_probe_sha256": next(
            iter(probe_fingerprints)
        ),
        "summaries": summaries,
        "paired_comparisons": comparisons,
        "paired_comparison_count": len(
            comparisons
        ),
    }


def analyze_frequency_results(
    records: Sequence[Mapping],
) -> dict:
    """Analyze matched frequency-grid convergence."""

    validate_unique_records(
        records,
        (
            "seed",
            "design_id",
            "topology",
            "frequency_points",
        ),
    )

    groups = group_records(
        records,
        (
            "topology",
            "frequency_points",
        ),
    )

    metric_paths = tuple(
        f"metrics.{name}"
        for name in FREQUENCY_METRICS
    )

    topologies = sorted({
        record["topology"]
        for record in records
    })

    budgets = sorted({
        record["frequency_points"]
        for record in records
    })

    summaries = []

    comparisons = []

    convergence_records = []

    for topology in topologies:

        baseline = groups[
            (topology, budgets[0])
        ]

        for budget in budgets:

            group = groups[
                (topology, budget)
            ]

            validate_matched_observations(
                baseline,
                group,
                identity_fields=(
                    "seed",
                    "design_id",
                ),
                matched_fields=(
                    "parameters",
                    "effective_sampling_seed",
                    "reference_frequency_points",
                ),
            )

            summaries.append(
                {
                    "topology": topology,
                    "frequency_points": budget,
                    "metrics": summarize_group(
                        group,
                        metric_paths,
                    ),
                }
            )

        for coarse, fine in zip(
            budgets[:-1],
            budgets[1:],
        ):

            coarse_group = groups[
                (topology, coarse)
            ]

            fine_group = groups[
                (topology, fine)
            ]

            for path in metric_paths:

                comparison = compare_groups(
                    baseline=coarse_group,
                    candidate=fine_group,
                    metric_path=path,
                    lower_is_better=True,
                    identity_fields=(
                        "seed",
                        "design_id",
                    ),
                    matched_fields=(
                        "parameters",
                        "effective_sampling_seed",
                        "reference_frequency_points",
                    ),
                )

                comparison.update(
                    {
                        "topology": topology,
                        "coarse_frequency_points": coarse,
                        "fine_frequency_points": fine,
                    }
                )

                comparisons.append(comparison)

                for pair in comparison[
                    "per_seed_results"
                ]:

                    order = (
                        observed_convergence_order(
                            coarse_step=(
                                1.0 / (coarse - 1)
                            ),
                            fine_step=(
                                1.0 / (fine - 1)
                            ),
                            coarse_error=(
                                pair["baseline"]
                            ),
                            fine_error=(
                                pair["candidate"]
                            ),
                        )
                        if pair["valid_pair"]
                        else None
                    )

                    convergence_records.append(
                        {
                            "seed": pair["seed"],
                            "topology": topology,
                            "metric_path": path,
                            "coarse_frequency_points": (
                                coarse
                            ),
                            "fine_frequency_points": fine,
                            "observed_order": order,
                        }
                    )

    return {
        "study": "frequency_convergence",
        "aggregation_unit": "seed",
        "record_count": len(records),
        "topologies": topologies,
        "frequency_budgets": budgets,
        "summaries": summaries,
        "paired_comparisons": comparisons,
        "paired_comparison_count": len(
            comparisons
        ),
        "observed_convergence_orders": (
            convergence_records
        ),
    }


def analyze_sensitivity_results(
    records: Sequence[Mapping],
) -> dict:
    """Analyze physical sensitivity and derivative convergence."""

    validate_unique_records(
        records,
        (
            "seed",
            "design_id",
            "topology",
            "parameter_name",
            "step_size",
        ),
    )

    groups = group_records(
        records,
        (
            "topology",
            "parameter_name",
            "step_size",
        ),
    )

    metric_paths = tuple(
        f"metrics.{name}"
        for name in SENSITIVITY_METRICS
    )

    derivative_error_paths = tuple(
        path
        for path in metric_paths
        if path.startswith(
            "metrics.derivative_"
        )
    )

    topologies = sorted({
        record["topology"]
        for record in records
    })

    parameters = sorted({
        record["parameter_name"]
        for record in records
    })

    steps = sorted(
        {
            record["step_size"]
            for record in records
        },
        reverse=True,
    )

    summaries = []

    comparisons = []

    convergence_records = []

    for topology in topologies:

        for parameter in parameters:

            baseline = groups[
                (
                    topology,
                    parameter,
                    steps[0],
                )
            ]

            for step in steps:

                group = groups[
                    (
                        topology,
                        parameter,
                        step,
                    )
                ]

                validate_matched_observations(
                    baseline,
                    group,
                    identity_fields=(
                        "seed",
                        "design_id",
                    ),
                    matched_fields=(
                        "parameters",
                        "effective_sampling_seed",
                        "frequency_points",
                        "reference_step_size",
                    ),
                )

                summaries.append(
                    {
                        "topology": topology,
                        "parameter_name": parameter,
                        "step_size": step,
                        "metrics": summarize_group(
                            group,
                            metric_paths,
                        ),
                    }
                )

            for coarse, fine in zip(
                steps[:-1],
                steps[1:],
            ):

                coarse_group = groups[
                    (
                        topology,
                        parameter,
                        coarse,
                    )
                ]

                fine_group = groups[
                    (
                        topology,
                        parameter,
                        fine,
                    )
                ]

                for path in derivative_error_paths:

                    comparison = compare_groups(
                        baseline=coarse_group,
                        candidate=fine_group,
                        metric_path=path,
                        lower_is_better=True,
                        identity_fields=(
                            "seed",
                            "design_id",
                        ),
                        matched_fields=(
                            "parameters",
                            "effective_sampling_seed",
                            "frequency_points",
                            "reference_step_size",
                        ),
                    )

                    comparison.update(
                        {
                            "topology": topology,
                            "parameter_name": parameter,
                            "coarse_step_size": coarse,
                            "fine_step_size": fine,
                        }
                    )

                    comparisons.append(comparison)

                    for pair in comparison[
                        "per_seed_results"
                    ]:

                        order = (
                            observed_convergence_order(
                                coarse_step=coarse,
                                fine_step=fine,
                                coarse_error=(
                                    pair["baseline"]
                                ),
                                fine_error=(
                                    pair["candidate"]
                                ),
                            )
                            if pair["valid_pair"]
                            else None
                        )

                        convergence_records.append(
                            {
                                "seed": pair["seed"],
                                "topology": topology,
                                "parameter_name": (
                                    parameter
                                ),
                                "metric_path": path,
                                "coarse_step_size": (
                                    coarse
                                ),
                                "fine_step_size": fine,
                                "observed_order": order,
                            }
                        )

    return {
        "study": "parameter_sensitivity",
        "aggregation_unit": "seed",
        "record_count": len(records),
        "topologies": topologies,
        "parameters": parameters,
        "step_sizes": steps,
        "summaries": summaries,
        "paired_comparisons": comparisons,
        "paired_comparison_count": len(
            comparisons
        ),
        "observed_convergence_orders": (
            convergence_records
        ),
    }


def analyze_p02_experiment(
    sampling_results: Sequence[Mapping],
    frequency_records: Sequence[Mapping],
    sensitivity_records: Sequence[Mapping],
    sampling_metric_directions: Mapping | None = None,
) -> dict:
    """Create the complete P02 statistical report."""

    sampling = analyze_sampling_results(
        sampling_results,
        metric_directions=(
            sampling_metric_directions
        ),
    )

    frequency = analyze_frequency_results(
        frequency_records
    )

    sensitivity = analyze_sensitivity_results(
        sensitivity_records
    )

    return {
        "experiment_id": "P02",
        "analysis_type": (
            "descriptive_paired_seed_analysis"
        ),
        "aggregation_unit": "seed",
        "within_seed_aggregation": "mean",
        "standard_deviation_ddof": 1,
        "effect_size": "paired_cohens_dz",
        "missing_metric_policy": (
            "preserve_undefined_and_exclude_incomplete_seed"
        ),
        "hypothesis_significance_testing": False,
        "sampling": sampling,
        "frequency_convergence": frequency,
        "parameter_sensitivity": sensitivity,
        "total_paired_metric_comparisons": (
            sampling["paired_comparison_count"]
            + frequency["paired_comparison_count"]
            + sensitivity["paired_comparison_count"]
        ),
        "limitations": [
            "Small number of randomized seeds.",
            "Nested observations are not independent.",
            "Paired effects are descriptive estimates.",
            "Dense numerical references are not exact truth.",
            "Convergence orders depend on reference accuracy.",
            "No statistical significance claims are made.",
        ],
    }

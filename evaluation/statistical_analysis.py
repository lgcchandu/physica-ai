"""Seed-level statistical analysis for PhysicaAI research."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence

import numpy as np


def validate_numeric_vector(
    values: Sequence[float],
    name: str = "values",
) -> np.ndarray:
    """Validate a nonempty finite real-valued vector."""

    array = np.asarray(values)

    if array.dtype.kind not in "iuf":
        raise ValueError(
            f"{name} must contain real numeric values"
        )

    array = np.asarray(
        array,
        dtype=np.float64,
    )

    if array.ndim != 1 or array.size == 0:
        raise ValueError(
            f"{name} must be a nonempty vector"
        )

    if not np.all(np.isfinite(array)):
        raise ValueError(
            f"{name} contains nonfinite values"
        )

    return array


def descriptive_statistics(
    values: Sequence[float],
) -> dict:
    """Calculate descriptive statistics without imputation."""

    array = validate_numeric_vector(values)

    count = int(array.size)

    mean = float(np.mean(array))

    standard_deviation = (
        float(np.std(array, ddof=1))
        if count >= 2
        else None
    )

    return {
        "count": count,
        "mean": mean,
        "median": float(np.median(array)),
        "standard_deviation": standard_deviation,
        "minimum": float(np.min(array)),
        "maximum": float(np.max(array)),
        "first_quartile": float(
            np.percentile(array, 25)
        ),
        "third_quartile": float(
            np.percentile(array, 75)
        ),
        "interquartile_range": float(
            np.percentile(array, 75)
            - np.percentile(array, 25)
        ),
        "standard_error": (
            standard_deviation / np.sqrt(count)
            if standard_deviation is not None
            else None
        ),
        "coefficient_of_variation": (
            standard_deviation / abs(mean)
            if (
                standard_deviation is not None
                and mean != 0.0
            )
            else None
        ),
    }


def validate_metric_value(
    value: float | None,
) -> float | None:
    """Validate a scalar metric, preserving undefined values."""

    if value is None:
        return None

    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(
            value,
            (int, float, np.integer, np.floating),
        )
    ):
        raise ValueError(
            "Metric must be numeric or None"
        )

    value = float(value)

    if not np.isfinite(value):
        raise ValueError(
            "Metric contains a nonfinite value"
        )

    return value


def extract_nested_metric(
    record: Mapping,
    metric_path: str,
) -> float | None:
    """Extract a scalar metric from a nested record."""

    if not isinstance(metric_path, str):
        raise TypeError(
            "Metric path must be a string"
        )

    keys = metric_path.split(".")

    if not keys or any(not key for key in keys):
        raise ValueError(
            "Invalid metric path"
        )

    value = record

    for key in keys:

        if not isinstance(value, Mapping):
            raise KeyError(
                f"Invalid metric path: {metric_path}"
            )

        if key not in value:
            raise KeyError(
                f"Missing metric: {metric_path}"
            )

        value = value[key]

    return validate_metric_value(value)


def aggregate_seed_values(
    records: Sequence[Mapping],
    metric_path: str,
    seed_key: str = "seed",
    aggregation: str = "mean",
) -> dict:
    """Aggregate observations within each experimental seed."""

    if aggregation not in (
        "mean",
        "median",
        "maximum",
        "minimum",
    ):
        raise ValueError(
            "Unsupported seed aggregation method"
        )

    if not records:
        raise ValueError(
            "Records cannot be empty"
        )

    grouped = defaultdict(list)

    observation_counts = defaultdict(int)

    undefined_counts = defaultdict(int)

    for record in records:

        seed = record[seed_key]

        if (
            isinstance(seed, (bool, np.bool_))
            or not isinstance(
                seed,
                (int, np.integer),
            )
            or seed < 0
        ):
            raise ValueError(
                "Seed must be a nonnegative integer"
            )

        seed = int(seed)

        observation_counts[seed] += 1

        value = extract_nested_metric(
            record,
            metric_path,
        )

        if value is None:
            undefined_counts[seed] += 1
        else:
            grouped[seed].append(value)

    aggregation_functions = {
        "mean": np.mean,
        "median": np.median,
        "maximum": np.max,
        "minimum": np.min,
    }

    aggregate = aggregation_functions[
        aggregation
    ]

    seed_records = []

    valid_seed_values = []

    for seed in sorted(observation_counts):

        values = grouped[seed]

        # Do not silently compare partially observed seeds.
        complete = (
            undefined_counts[seed] == 0
        )

        seed_value = (
            float(aggregate(values))
            if values and complete
            else None
        )

        if seed_value is not None:
            valid_seed_values.append(seed_value)

        seed_records.append(
            {
                "seed": seed,
                "value": seed_value,
                "observation_count": (
                    observation_counts[seed]
                ),
                "valid_observation_count": (
                    len(values)
                ),
                "undefined_observation_count": (
                    undefined_counts[seed]
                ),
                "complete": complete,
            }
        )

    return {
        "metric_path": metric_path,
        "aggregation_unit": "seed",
        "within_seed_aggregation": aggregation,
        "seed_count": len(seed_records),
        "valid_seed_count": len(
            valid_seed_values
        ),
        "undefined_seed_count": (
            len(seed_records)
            - len(valid_seed_values)
        ),
        "observation_count": len(records),
        "undefined_observation_count": sum(
            undefined_counts.values()
        ),
        "seed_records": seed_records,
        "statistics": (
            descriptive_statistics(
                valid_seed_values
            )
            if valid_seed_values
            else None
        ),
    }


def paired_standardized_effect(
    differences: Sequence[float],
) -> float | None:
    """Calculate paired Cohen's dz."""

    array = validate_numeric_vector(
        differences,
        name="paired differences",
    )

    if array.size < 2:
        return None

    standard_deviation = float(
        np.std(array, ddof=1)
    )

    if standard_deviation == 0.0:
        return None

    effect = float(
        np.mean(array)
        / standard_deviation
    )

    if not np.isfinite(effect):
        raise ValueError(
            "Nonfinite standardized effect size"
        )

    return effect


def seed_value_mapping(
    aggregation_result: Mapping,
) -> dict:
    """Convert seed aggregation records into a mapping."""

    result = {}

    for record in aggregation_result[
        "seed_records"
    ]:

        seed = record["seed"]

        if seed in result:
            raise ValueError(
                "Duplicate seed aggregation record"
            )

        result[seed] = validate_metric_value(
            record["value"]
        )

    return result


def paired_seed_comparison(
    baseline: Mapping,
    candidate: Mapping,
    lower_is_better: bool = True,
) -> dict:
    """Compare candidate and baseline under matched seeds."""

    if not isinstance(lower_is_better, bool):
        raise TypeError(
            "lower_is_better must be boolean"
        )

    if set(baseline) != set(candidate):
        raise ValueError(
            "Baseline and candidate seeds must match"
        )

    if not baseline:
        raise ValueError(
            "At least one matched seed is required"
        )

    records = []

    baseline_values = []

    candidate_values = []

    improvements = []

    percentage_improvements = []

    for seed in sorted(baseline):

        baseline_value = validate_metric_value(
            baseline[seed]
        )

        candidate_value = validate_metric_value(
            candidate[seed]
        )

        if (
            baseline_value is None
            or candidate_value is None
        ):

            records.append(
                {
                    "seed": seed,
                    "baseline": baseline_value,
                    "candidate": candidate_value,
                    "absolute_improvement": None,
                    "percentage_improvement": None,
                    "valid_pair": False,
                }
            )

            continue

        improvement = (
            baseline_value - candidate_value
            if lower_is_better
            else candidate_value - baseline_value
        )

        percentage = (
            100.0
            * improvement
            / abs(baseline_value)
            if baseline_value != 0.0
            else None
        )

        improvement = validate_metric_value(
            improvement
        )

        percentage = validate_metric_value(
            percentage
        )

        baseline_values.append(
            baseline_value
        )

        candidate_values.append(
            candidate_value
        )

        improvements.append(
            improvement
        )

        if percentage is not None:
            percentage_improvements.append(
                percentage
            )

        records.append(
            {
                "seed": seed,
                "baseline": baseline_value,
                "candidate": candidate_value,
                "absolute_improvement": improvement,
                "percentage_improvement": percentage,
                "valid_pair": True,
            }
        )

    valid_count = len(improvements)

    baseline_statistics = (
        descriptive_statistics(
            baseline_values
        )
        if valid_count
        else None
    )

    candidate_statistics = (
        descriptive_statistics(
            candidate_values
        )
        if valid_count
        else None
    )

    mean_baseline = (
        baseline_statistics["mean"]
        if baseline_statistics is not None
        else None
    )

    mean_improvement = (
        float(np.mean(improvements))
        if valid_count
        else None
    )

    return {
        "aggregation_unit": "seed",
        "lower_is_better": lower_is_better,
        "positive_improvement_is_better": True,
        "matched_seed_count": len(baseline),
        "valid_pair_count": valid_count,
        "undefined_pair_count": (
            len(baseline) - valid_count
        ),
        "baseline_statistics": baseline_statistics,
        "candidate_statistics": candidate_statistics,
        "absolute_improvement_statistics": (
            descriptive_statistics(
                improvements
            )
            if valid_count
            else None
        ),
        "percentage_improvement_statistics": (
            descriptive_statistics(
                percentage_improvements
            )
            if percentage_improvements
            else None
        ),
        "percentage_defined_pair_count": len(
            percentage_improvements
        ),
        "percentage_improvement_of_means": (
            100.0
            * mean_improvement
            / abs(mean_baseline)
            if (
                mean_baseline is not None
                and mean_baseline != 0.0
            )
            else None
        ),
        "paired_cohens_dz": (
            paired_standardized_effect(
                improvements
            )
            if valid_count
            else None
        ),
        "improved_seed_count": sum(
            value > 0.0
            for value in improvements
        ),
        "worsened_seed_count": sum(
            value < 0.0
            for value in improvements
        ),
        "tied_seed_count": sum(
            value == 0.0
            for value in improvements
        ),
        "per_seed_results": records,
    }


def observed_convergence_order(
    coarse_step: float,
    fine_step: float,
    coarse_error: float,
    fine_error: float,
) -> float | None:
    """Estimate observed numerical convergence order."""

    coarse_step = validate_metric_value(
        coarse_step
    )

    fine_step = validate_metric_value(
        fine_step
    )

    coarse_error = validate_metric_value(
        coarse_error
    )

    fine_error = validate_metric_value(
        fine_error
    )

    if any(
        value is None
        for value in (
            coarse_step,
            fine_step,
            coarse_error,
            fine_error,
        )
    ):
        return None

    if not (
        coarse_step > fine_step > 0.0
    ):
        raise ValueError(
            "Expected coarse step > fine step > 0"
        )

    if (
        coarse_error < 0.0
        or fine_error < 0.0
    ):
        raise ValueError(
            "Numerical errors cannot be negative"
        )

    if (
        coarse_error == 0.0
        or fine_error == 0.0
    ):
        return None

    order = float(
        (
            np.log(coarse_error)
            - np.log(fine_error)
        )
        / (
            np.log(coarse_step)
            - np.log(fine_step)
        )
    )

    return validate_metric_value(order)

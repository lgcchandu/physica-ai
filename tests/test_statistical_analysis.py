"""Statistical correctness tests for PhysicaAI P02."""

import json

import numpy as np
import pytest

from evaluation.statistical_analysis import (
    validate_numeric_vector,
    validate_metric_value,
    descriptive_statistics,
    extract_nested_metric,
    aggregate_seed_values,
    paired_standardized_effect,
    seed_value_mapping,
    paired_seed_comparison,
    observed_convergence_order,
)


@pytest.mark.parametrize(
    "values",
    [
        [],
        [1.0, np.nan],
        [1.0, np.inf],
        [[1.0, 2.0]],
        [1.0 + 1j],
        ["1", "2"],
    ],
)
def test_invalid_numeric_vectors(values):
    with pytest.raises(ValueError):
        validate_numeric_vector(values)


def test_known_descriptive_statistics():
    result = descriptive_statistics(
        [1, 2, 3, 4, 5]
    )

    assert result["count"] == 5
    assert result["mean"] == 3.0
    assert result["median"] == 3.0
    assert result["minimum"] == 1.0
    assert result["maximum"] == 5.0

    assert result["standard_deviation"] == pytest.approx(
        np.sqrt(2.5)
    )


def test_single_observation_statistics():
    result = descriptive_statistics([5.0])

    assert result["mean"] == 5.0
    assert result["standard_deviation"] is None
    assert result["standard_error"] is None


def test_zero_mean_coefficient_of_variation():
    result = descriptive_statistics(
        [-1.0, 1.0]
    )

    assert result["coefficient_of_variation"] is None


@pytest.mark.parametrize(
    "value",
    [True, np.nan, np.inf, "1", 1 + 2j],
)
def test_invalid_scalar_metrics(value):
    with pytest.raises(ValueError):
        validate_metric_value(value)


def test_undefined_metric_preserved():
    assert validate_metric_value(None) is None


def test_nested_metric_extraction():
    record = {
        "metrics": {
            "error": 0.25,
        },
    }

    assert extract_nested_metric(
        record, "metrics.error"
    ) == 0.25


def test_missing_nested_metric():
    with pytest.raises(KeyError):
        extract_nested_metric(
            {"metrics": {}},
            "metrics.error",
        )


def test_seed_aggregation():
    records = [
        {"seed": 42, "error": 1.0},
        {"seed": 42, "error": 3.0},
        {"seed": 43, "error": 6.0},
        {"seed": 43, "error": 8.0},
    ]

    result = aggregate_seed_values(
        records,
        "error",
    )

    assert result["seed_count"] == 2
    assert result["observation_count"] == 4

    assert seed_value_mapping(result) == {
        42: 2.0,
        43: 7.0,
    }

    assert result["statistics"]["mean"] == 4.5


def test_seed_aggregation_prevents_pseudoreplication():
    records = [
        {"seed": 42, "error": 1.0}
        for _ in range(100)
    ]

    records.append(
        {"seed": 43, "error": 9.0}
    )

    result = aggregate_seed_values(
        records,
        "error",
    )

    assert result["statistics"]["count"] == 2
    assert result["statistics"]["mean"] == 5.0


def test_incomplete_seed_is_preserved():
    records = [
        {"seed": 42, "error": 1.0},
        {"seed": 42, "error": None},
        {"seed": 43, "error": 2.0},
    ]

    result = aggregate_seed_values(
        records,
        "error",
    )

    assert result["undefined_seed_count"] == 1
    assert result["valid_seed_count"] == 1

    assert seed_value_mapping(result) == {
        42: None,
        43: 2.0,
    }


def test_all_undefined_seed_values():
    result = aggregate_seed_values(
        [{"seed": 42, "error": None}],
        "error",
    )

    assert result["statistics"] is None


def test_known_paired_effect_size():
    effect = paired_standardized_effect(
        [1.0, 2.0, 3.0]
    )

    assert effect == pytest.approx(2.0)


def test_constant_paired_effect_undefined():
    assert paired_standardized_effect(
        [1.0, 1.0, 1.0]
    ) is None


def test_single_pair_effect_undefined():
    assert paired_standardized_effect(
        [1.0]
    ) is None


def test_lower_is_better_comparison():
    result = paired_seed_comparison(
        baseline={42: 10.0, 43: 20.0},
        candidate={42: 5.0, 43: 10.0},
        lower_is_better=True,
    )

    assert result["improved_seed_count"] == 2

    assert result[
        "percentage_improvement_of_means"
    ] == pytest.approx(50.0)


def test_higher_is_better_comparison():
    result = paired_seed_comparison(
        baseline={42: 10.0},
        candidate={42: 15.0},
        lower_is_better=False,
    )

    assert result[
        "percentage_improvement_of_means"
    ] == pytest.approx(50.0)


def test_negative_improvements_preserved():
    result = paired_seed_comparison(
        baseline={42: 10.0},
        candidate={42: 15.0},
    )

    assert result["worsened_seed_count"] == 1

    assert result[
        "percentage_improvement_of_means"
    ] == pytest.approx(-50.0)


def test_zero_baseline_percentage_undefined():
    result = paired_seed_comparison(
        baseline={42: 0.0},
        candidate={42: 1.0},
    )

    assert result[
        "percentage_improvement_of_means"
    ] is None

    assert result[
        "percentage_defined_pair_count"
    ] == 0


def test_unmatched_seeds_rejected():
    with pytest.raises(ValueError):
        paired_seed_comparison(
            baseline={42: 1.0},
            candidate={43: 1.0},
        )


def test_undefined_pair_preserved():
    result = paired_seed_comparison(
        baseline={42: None, 43: 2.0},
        candidate={42: 1.0, 43: 1.0},
    )

    assert result["valid_pair_count"] == 1
    assert result["undefined_pair_count"] == 1


def test_second_order_convergence():
    order = observed_convergence_order(
        coarse_step=0.1,
        fine_step=0.01,
        coarse_error=0.01,
        fine_error=0.0001,
    )

    assert order == pytest.approx(2.0)


def test_zero_error_convergence_undefined():
    assert observed_convergence_order(
        0.1, 0.01, 0.01, 0.0
    ) is None


def test_negative_convergence_order_preserved():
    order = observed_convergence_order(
        0.1, 0.01, 0.01, 0.1
    )

    assert order == pytest.approx(-1.0)


def test_invalid_convergence_step_order():
    with pytest.raises(ValueError):
        observed_convergence_order(
            0.01, 0.1, 0.01, 0.001
        )


def test_statistics_json_serialization():
    result = paired_seed_comparison(
        baseline={42: 1.0, 43: 2.0},
        candidate={42: 0.5, 43: 1.0},
    )

    encoded = json.dumps(
        result,
        allow_nan=False,
    )

    assert json.loads(encoded) == result

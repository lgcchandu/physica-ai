"""Validation tests for multidimensional sampling quality."""

import json

import numpy as np
import pytest

from scipy.stats import qmc

from evaluation.sampling_quality import (
    validate_quality_samples,
    discrepancy_metrics,
    grid_coverage_metrics,
    marginal_uniformity_metrics,
    parameter_correlation_metrics,
    evaluate_sampling_quality,
)


@pytest.fixture
def balanced_samples():
    return np.array(
        [
            [0.25, 0.25],
            [0.25, 0.75],
            [0.75, 0.25],
            [0.75, 0.75],
        ],
        dtype=np.float64,
    )


def test_valid_sampling_coordinates(balanced_samples):
    result = validate_quality_samples(
        balanced_samples
    )

    assert result.shape == (4, 2)
    assert result.dtype == np.float64


@pytest.mark.parametrize(
    "samples",
    [
        [],
        [0.1, 0.2],
        [[0.1, 0.2]],
        [[0.1, 0.2], [0.1, 0.2]],
        [[-0.1, 0.2], [0.3, 0.4]],
        [[1.1, 0.2], [0.3, 0.4]],
        [[np.nan, 0.2], [0.3, 0.4]],
        [[np.inf, 0.2], [0.3, 0.4]],
        [[0.1 + 1j, 0.2], [0.3, 0.4]],
    ],
)
def test_invalid_sampling_coordinates(samples):
    with pytest.raises(ValueError):
        validate_quality_samples(samples)


def test_centered_discrepancy_reference(
    balanced_samples,
):
    result = discrepancy_metrics(
        balanced_samples
    )

    expected = qmc.discrepancy(
        balanced_samples,
        method="CD",
    )

    assert result[
        "centered_discrepancy"
    ] == pytest.approx(expected)


@pytest.mark.parametrize(
    "metric,method",
    [
        ("centered_discrepancy", "CD"),
        ("wrap_around_discrepancy", "WD"),
        ("mixture_discrepancy", "MD"),
        ("l2_star_discrepancy", "L2-star"),
    ],
)
def test_discrepancy_reference_methods(
    balanced_samples,
    metric,
    method,
):
    result = discrepancy_metrics(
        balanced_samples
    )

    expected = qmc.discrepancy(
        balanced_samples,
        method=method,
    )

    assert result[metric] == pytest.approx(
        expected,
        abs=1e-14,
        rel=1e-12,
    )


def test_balanced_grid_coverage(balanced_samples):
    result = grid_coverage_metrics(
        balanced_samples,
        2,
    )

    assert result["coverage_ratio"] == 1.0

    assert result["empty_cell_ratio"] == 0.0

    assert result[
        "occupancy_total_variation"
    ] == pytest.approx(0.0)

    assert result["sample_count_preserved"]


def test_grid_boundary_coordinates():
    samples = np.array(
        [
            [0.0, 0.0],
            [1.0, 1.0],
        ]
    )

    result = grid_coverage_metrics(
        samples,
        2,
    )

    assert result["coverage_ratio"] == 0.5

    assert result["sample_count_preserved"]


@pytest.mark.parametrize(
    "resolution",
    [2, 4, 8, 16],
)
def test_grid_sample_conservation(
    balanced_samples,
    resolution,
):
    result = grid_coverage_metrics(
        balanced_samples,
        resolution,
    )

    assert result["sample_count_preserved"]

    assert 0.0 <= result["coverage_ratio"] <= 1.0

    assert 0.0 <= result["empty_cell_ratio"] <= 1.0

    assert (
        result["coverage_ratio"]
        + result["empty_cell_ratio"]
    ) == pytest.approx(1.0)

    assert (
        result["coverage_ratio"]
        <= result["maximum_possible_coverage_ratio"]
        + 1e-14
    )


def test_sparse_grid_coverage_efficiency(
    balanced_samples,
):
    result = grid_coverage_metrics(
        balanced_samples,
        4,
    )

    assert result[
        "coverage_ratio"
    ] == pytest.approx(0.25)

    assert result[
        "relative_coverage_efficiency"
    ] == pytest.approx(1.0)


def test_quality_evaluation_does_not_mutate_input(
    balanced_samples,
):
    original = balanced_samples.copy()

    evaluate_sampling_quality(
        balanced_samples
    )

    np.testing.assert_array_equal(
        balanced_samples,
        original,
    )


def test_constant_parameter_correlation_rejected():
    samples = np.array(
        [
            [0.5, 0.1],
            [0.5, 0.4],
            [0.5, 0.9],
        ]
    )

    with pytest.raises(ValueError):
        parameter_correlation_metrics(
            samples
        )


def test_marginal_uniformity_serialization(
    balanced_samples,
):
    result = marginal_uniformity_metrics(
        balanced_samples
    )

    json.dumps(
        result,
        allow_nan=False,
    )


@pytest.mark.parametrize(
    "method",
    ["uniform", "latin_hypercube", "sobol"],
)
def test_sampling_quality_integration(method):
    if method == "uniform":
        samples = np.random.default_rng(
            42
        ).random((64, 3))

    elif method == "latin_hypercube":
        samples = qmc.LatinHypercube(
            d=3,
            seed=42,
        ).random(64)

    else:
        samples = qmc.Sobol(
            d=3,
            scramble=True,
            seed=42,
        ).random_base2(6)

    result = evaluate_sampling_quality(
        samples
    )

    assert result["sample_count"] == 64
    assert result["dimensions"] == 3

    assert result[
        "coordinate_space"
    ] == "unit_hypercube"

    for value in result["discrepancy"].values():
        assert np.isfinite(value)
        assert value >= 0.0

    for resolution in (2, 4, 8, 16):
        coverage = result[
            "grid_coverage"
        ][str(resolution)]

        assert coverage[
            "sample_count_preserved"
        ]

    json.dumps(
        result,
        allow_nan=False,
    )


def test_quality_evaluation_reproducibility():
    samples = qmc.Sobol(
        d=3,
        scramble=True,
        seed=42,
    ).random_base2(6)

    first = evaluate_sampling_quality(
        samples
    )

    second = evaluate_sampling_quality(
        samples.copy()
    )

    assert json.dumps(
        first,
        sort_keys=True,
        allow_nan=False,
    ) == json.dumps(
        second,
        sort_keys=True,
        allow_nan=False,
    )

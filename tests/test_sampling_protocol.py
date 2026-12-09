"""Validation tests for matched-budget P02 sampling."""

import numpy as np
import pytest

from experiments.sampling_study import (
    SamplingRun,
    generate_sampling_run,
    sampling_fingerprint,
    verify_sampling_reproducibility,
    verify_sobol_nested_prefix,
    marginal_stratification_metrics,
)

from experiments.sampling_protocol import (
    SamplingProtocol,
    build_sampling_runs,
    validate_matched_budgets,
    create_pilot_protocol,
    create_full_protocol,
)


METHODS = (
    "uniform",
    "latin_hypercube",
    "sobol",
)


def test_pilot_configuration_count():
    protocol = create_pilot_protocol()

    assert protocol.configuration_count == 12

    assert protocol.total_sample_instances == 1152

    assert protocol.sample_instances_per_method == 384


def test_full_configuration_count():
    protocol = create_full_protocol()

    assert protocol.configuration_count == 105

    assert protocol.total_sample_instances == 121920

    assert protocol.sample_instances_per_method == 40640


@pytest.mark.parametrize(
    "factory",
    [
        create_pilot_protocol,
        create_full_protocol,
    ],
)
def test_matched_sampling_budgets(factory):
    protocol = factory()

    runs = build_sampling_runs(
        protocol
    )

    validation = validate_matched_budgets(
        protocol,
        runs,
    )

    assert validation["passed"]

    assert validation["matched_budgets"]

    assert validation[
        "missing_configuration_count"
    ] == 0

    assert validation[
        "duplicate_configuration_count"
    ] == 0

    assert len({
        run.run_id
        for run in runs
    }) == protocol.configuration_count


def test_missing_sampling_run_rejected():
    protocol = create_pilot_protocol()

    runs = build_sampling_runs(
        protocol
    )

    with pytest.raises(ValueError):
        validate_matched_budgets(
            protocol,
            runs[:-1],
        )


def test_duplicate_sampling_run_rejected():
    protocol = create_pilot_protocol()

    runs = list(
        build_sampling_runs(protocol)
    )

    runs[-1] = runs[0]

    with pytest.raises(ValueError):
        validate_matched_budgets(
            protocol,
            runs,
        )


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("seed", [42, 43])
def test_sampling_reproducibility(method, seed):
    configuration = SamplingRun(
        method=method,
        sample_count=64,
        dimensions=3,
        seed=seed,
        scramble=True,
    )

    result = verify_sampling_reproducibility(
        configuration
    )

    assert result["passed"]
    assert result["exact_array_match"]
    assert result["fingerprint_match"]


@pytest.mark.parametrize("method", METHODS)
def test_sampling_coordinates(method):
    configuration = SamplingRun(
        method=method,
        sample_count=64,
        dimensions=3,
        seed=42,
    )

    samples = generate_sampling_run(
        configuration
    )

    assert samples.shape == (64, 3)

    assert np.all(np.isfinite(samples))

    assert np.all(samples >= 0.0)
    assert np.all(samples <= 1.0)

    assert np.unique(
        samples,
        axis=0,
    ).shape[0] == 64


@pytest.mark.parametrize("method", METHODS)
def test_different_sampling_seeds(method):
    first = generate_sampling_run(
        SamplingRun(
            method=method,
            sample_count=64,
            dimensions=3,
            seed=42,
        )
    )

    second = generate_sampling_run(
        SamplingRun(
            method=method,
            sample_count=64,
            dimensions=3,
            seed=43,
        )
    )

    assert not np.array_equal(
        first,
        second,
    )

    assert (
        sampling_fingerprint(first)
        != sampling_fingerprint(second)
    )


@pytest.mark.parametrize(
    "budget",
    [64, 128, 256],
)
def test_latin_hypercube_stratification(budget):
    configuration = SamplingRun(
        method="latin_hypercube",
        sample_count=budget,
        dimensions=3,
        seed=42,
    )

    samples = generate_sampling_run(
        configuration
    )

    result = marginal_stratification_metrics(
        samples
    )

    assert result[
        "perfect_marginal_stratification"
    ]

    assert result[
        "marginal_stratification_error"
    ] == 0.0

    assert result["total_empty_strata"] == 0

    assert result[
        "total_multiply_occupied_strata"
    ] == 0


@pytest.mark.parametrize("seed", [42, 43, 44, 45, 46])
@pytest.mark.parametrize("budget", [64, 128, 256])
def test_sobol_nested_prefix(seed, budget):
    configuration = SamplingRun(
        method="sobol",
        sample_count=budget,
        dimensions=3,
        seed=seed,
        scramble=True,
    )

    result = verify_sobol_nested_prefix(
        configuration
    )

    assert result["passed"]
    assert result["exact_prefix_match"]
    assert result["fingerprint_match"]

    assert result[
        "larger_sample_count"
    ] == 2 * budget


@pytest.mark.parametrize(
    "budget",
    [3, 63, 65, 100],
)
def test_invalid_sobol_budget(budget):
    with pytest.raises(ValueError):
        SamplingRun(
            method="sobol",
            sample_count=budget,
            dimensions=3,
            seed=42,
        )


def test_fingerprint_changes_with_coordinates():
    samples = np.array(
        [
            [0.1, 0.2],
            [0.3, 0.4],
        ],
        dtype=np.float64,
    )

    modified = samples.copy()

    modified[0, 0] += 0.001

    assert (
        sampling_fingerprint(samples)
        != sampling_fingerprint(modified)
    )


def test_fingerprint_changes_with_row_order():
    samples = np.array(
        [
            [0.1, 0.2],
            [0.3, 0.4],
        ],
        dtype=np.float64,
    )

    assert (
        sampling_fingerprint(samples)
        != sampling_fingerprint(samples[::-1])
    )

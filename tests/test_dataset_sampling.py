"""Regression tests for scientific parameter sampling."""

import numpy as np
import pytest

from datasets.sampling import (
    ParameterSpec,
    SUPPORTED_METHODS,
    sample_unit_hypercube,
    scale_samples,
    sample_parameters,
    sampling_metrics,
)


@pytest.mark.parametrize("method", SUPPORTED_METHODS)
def test_sampling_shape(method):

    samples = sample_unit_hypercube(
        32, 3, method=method
    )

    assert samples.shape == (32, 3)
    assert samples.dtype == np.float64


@pytest.mark.parametrize("method", SUPPORTED_METHODS)
def test_sampling_bounds(method):

    samples = sample_unit_hypercube(
        64, 3, method=method
    )

    assert np.all(samples >= 0)
    assert np.all(samples <= 1)
    assert np.all(np.isfinite(samples))


@pytest.mark.parametrize("method", SUPPORTED_METHODS)
def test_sampling_reproducibility(method):

    first = sample_unit_hypercube(
        32, 3, method=method, seed=42
    )

    second = sample_unit_hypercube(
        32, 3, method=method, seed=42
    )

    np.testing.assert_array_equal(
        first,
        second,
    )


@pytest.mark.parametrize("method", SUPPORTED_METHODS)
def test_different_seeds(method):

    first = sample_unit_hypercube(
        32, 3, method=method, seed=42
    )

    second = sample_unit_hypercube(
        32, 3, method=method, seed=43
    )

    assert not np.array_equal(first, second)


def test_sobol_requires_power_of_two():

    with pytest.raises(ValueError):
        sample_unit_hypercube(
            30, 3, method="sobol"
        )


def test_latin_hypercube_stratification():

    count = 32

    samples = sample_unit_hypercube(
        count,
        3,
        method="latin_hypercube",
    )

    bins = np.floor(
        samples * count
    ).astype(int)

    for column in range(3):

        np.testing.assert_array_equal(
            np.sort(bins[:, column]),
            np.arange(count),
        )


def test_linear_scaling():

    specification = ParameterSpec(
        "resistance",
        10,
        100,
    )

    samples = np.array(
        [[0.0], [0.5], [1.0]]
    )

    scaled = scale_samples(
        samples,
        [specification],
    )

    np.testing.assert_allclose(
        scaled[:, 0],
        [10, 55, 100],
    )


def test_logarithmic_scaling():

    specification = ParameterSpec(
        "frequency",
        1,
        1000,
        scale="log",
    )

    scaled = scale_samples(
        np.array([[0.0], [0.5], [1.0]]),
        [specification],
    )

    np.testing.assert_allclose(
        scaled[:, 0],
        [1, np.sqrt(1000), 1000],
    )


@pytest.mark.parametrize("method", SUPPORTED_METHODS)
def test_physical_parameter_sampling(method):

    specifications = [
        ParameterSpec("R", 1, 100),
        ParameterSpec("L", 1e-8, 5e-7),
        ParameterSpec("C", 1e-11, 5e-10),
    ]

    samples = sample_parameters(
        specifications,
        64,
        method=method,
    )

    assert samples.shape == (64, 3)

    for index, spec in enumerate(specifications):

        assert np.all(
            samples[:, index] >= spec.minimum
        )

        assert np.all(
            samples[:, index] <= spec.maximum
        )


def test_sampling_metrics():

    samples = sample_unit_hypercube(
        32, 3
    )

    metrics = sampling_metrics(samples)

    assert metrics["sample_count"] == 32
    assert metrics["dimensions"] == 3
    assert metrics["unique_sample_count"] == 32
    assert metrics["duplicate_count"] == 0
    assert metrics["centered_discrepancy"] >= 0


def test_duplicate_sampling_metrics():

    samples = np.array(
        [[0.1, 0.2], [0.1, 0.2]]
    )

    metrics = sampling_metrics(samples)

    assert metrics["duplicate_count"] == 1


@pytest.mark.parametrize(
    "minimum,maximum",
    [
        (10, 1),
        (10, 10),
        (np.nan, 10),
        (1, np.inf),
    ],
)
def test_invalid_parameter_bounds(minimum, maximum):

    with pytest.raises(ValueError):
        ParameterSpec(
            "parameter",
            minimum,
            maximum,
        )


def test_invalid_logarithmic_bounds():

    with pytest.raises(ValueError):
        ParameterSpec(
            "parameter",
            0,
            100,
            scale="log",
        )


def test_invalid_parameter_scale():

    with pytest.raises(ValueError):
        ParameterSpec(
            "parameter",
            1,
            100,
            scale="unsupported",
        )


@pytest.mark.parametrize("count", [0, -1])
def test_invalid_sample_count(count):

    with pytest.raises(ValueError):
        sample_unit_hypercube(count, 3)


def test_invalid_sampling_method():

    with pytest.raises(ValueError):
        sample_unit_hypercube(
            32,
            3,
            method="unsupported",
        )


def test_invalid_seed():

    with pytest.raises(ValueError):
        sample_unit_hypercube(
            32,
            3,
            seed=-1,
        )


def test_boolean_sample_count():

    with pytest.raises(TypeError):
        sample_unit_hypercube(True, 3)


def test_duplicate_parameter_names():

    specifications = [
        ParameterSpec("R", 1, 10),
        ParameterSpec("R", 1, 10),
    ]

    with pytest.raises(ValueError):
        scale_samples(
            np.array([[0.5, 0.5]]),
            specifications,
        )


def test_invalid_unit_sample_bounds():

    with pytest.raises(ValueError):
        scale_samples(
            np.array([[1.5]]),
            [ParameterSpec("R", 1, 10)],
        )

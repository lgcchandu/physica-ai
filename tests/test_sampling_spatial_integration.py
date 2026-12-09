"""Independent spatial validation for PhysicaAI P02."""

import json

import numpy as np
import pytest

from experiments.spatial_sampling_protocol import iter_spatial_sampling_results

from experiments.sampling_protocol import (
    create_pilot_protocol,
)

from experiments.sampling_study import (
    sampling_fingerprint,
)

from experiments.p02_statistical_analysis import (
    analyze_sampling_results,
)


@pytest.fixture(scope="module")
def spatial_results():
    protocol = create_pilot_protocol()

    return list(
        iter_spatial_sampling_results(
            protocol,
            probe_count=1024,
            probe_seed=2026,
        )
    )


def brute_force_nearest_neighbors(samples):
    """Independent pairwise Euclidean distance calculation."""

    differences = (
        samples[:, None, :]
        - samples[None, :, :]
    )

    distances = np.sqrt(
        np.sum(
            differences ** 2,
            axis=-1,
        )
    )

    np.fill_diagonal(
        distances,
        np.inf,
    )

    return np.min(
        distances,
        axis=1,
    )


def brute_force_probe_distances(
    samples,
    probes,
):
    """Calculate minimum probe distances without KD-tree."""

    differences = (
        probes[:, None, :]
        - samples[None, :, :]
    )

    distances = np.sqrt(
        np.sum(
            differences ** 2,
            axis=-1,
        )
    )

    return np.min(
        distances,
        axis=1,
    )


def test_spatial_result_count(spatial_results):
    assert len(spatial_results) == 12


def test_shared_probe_fingerprint(spatial_results):
    fingerprints = {
        result["coverage_probe_sha256"]
        for result in spatial_results
    }

    assert len(fingerprints) == 1


def test_shared_probe_coordinates(spatial_results):
    reference = spatial_results[0][
        "coverage_probe_coordinates"
    ]

    assert reference.shape == (1024, 3)

    assert np.all(np.isfinite(reference))
    assert np.all(reference >= 0.0)
    assert np.all(reference <= 1.0)

    for result in spatial_results:
        np.testing.assert_array_equal(
            result["coverage_probe_coordinates"],
            reference,
        )


def test_probe_fingerprint_integrity(spatial_results):
    for result in spatial_results:
        expected = sampling_fingerprint(
            result["coverage_probe_coordinates"]
        )

        assert (
            result["coverage_probe_sha256"]
            == expected
        )


def test_minimum_nearest_neighbor_distance(
    spatial_results,
):
    for result in spatial_results:
        samples = result["unit_samples"]

        reference = brute_force_nearest_neighbors(
            samples
        )

        metrics = result[
            "spatial_quality"
        ]["nearest_neighbor"]

        assert metrics[
            "minimum_nearest_neighbor_distance"
        ] == pytest.approx(
            np.min(reference),
            abs=1e-14,
            rel=1e-12,
        )


def test_mean_nearest_neighbor_distance(
    spatial_results,
):
    for result in spatial_results:
        reference = brute_force_nearest_neighbors(
            result["unit_samples"]
        )

        metrics = result[
            "spatial_quality"
        ]["nearest_neighbor"]

        assert metrics[
            "mean_nearest_neighbor_distance"
        ] == pytest.approx(
            np.mean(reference),
            abs=1e-14,
            rel=1e-12,
        )


def test_nearest_neighbor_standard_deviation(
    spatial_results,
):
    for result in spatial_results:
        reference = brute_force_nearest_neighbors(
            result["unit_samples"]
        )

        metrics = result[
            "spatial_quality"
        ]["nearest_neighbor"]

        assert metrics[
            "nearest_neighbor_distance_std"
        ] == pytest.approx(
            np.std(reference, ddof=0),
            abs=1e-14,
            rel=1e-12,
        )


def test_nearest_neighbor_coefficient_of_variation(
    spatial_results,
):
    for result in spatial_results:
        reference = brute_force_nearest_neighbors(
            result["unit_samples"]
        )

        expected = (
            np.std(reference, ddof=0)
            / np.mean(reference)
        )

        metrics = result[
            "spatial_quality"
        ]["nearest_neighbor"]

        assert metrics[
            "nearest_neighbor_distance_cv"
        ] == pytest.approx(
            expected,
            abs=1e-14,
            rel=1e-12,
        )


@pytest.mark.parametrize(
    "metric,reduction",
    [
        ("mean_probe_distance", np.mean),
        ("maximum_probe_distance", np.max),
        (
            "p95_probe_distance",
            lambda values: np.percentile(values, 95),
        ),
    ],
)
def test_probe_distance_metrics(
    spatial_results,
    metric,
    reduction,
):
    for result in spatial_results:
        reference = brute_force_probe_distances(
            result["unit_samples"],
            result["coverage_probe_coordinates"],
        )

        metrics = result[
            "spatial_quality"
        ]["probe_coverage"]

        assert metrics[metric] == pytest.approx(
            reduction(reference),
            abs=1e-14,
            rel=1e-12,
        )


def test_probe_distance_ordering(spatial_results):
    for result in spatial_results:
        metrics = result[
            "spatial_quality"
        ]["probe_coverage"]

        assert (
            0.0
            <= metrics["mean_probe_distance"]
            <= metrics["maximum_probe_distance"]
        )

        assert (
            0.0
            <= metrics["p95_probe_distance"]
            <= metrics["maximum_probe_distance"]
        )


def test_sampling_quality_is_preserved(
    spatial_results,
):
    for result in spatial_results:
        quality = result["sampling_quality"]

        assert quality["sample_count"] == (
            result["configuration"]["sample_count"]
        )

        assert quality["discrepancy"][
            "centered_discrepancy"
        ] == pytest.approx(
            result["metrics"]["centered_discrepancy"]
        )


def test_sampling_statistical_integration(
    spatial_results,
):
    report = analyze_sampling_results(
        spatial_results
    )

    assert report["record_count"] == 12

    assert report["seeds"] == [42, 43]

    assert report["sample_budgets"] == [
        64,
        128,
    ]

    assert report["paired_comparison_count"] == 60

    for comparison in report["paired_comparisons"]:
        assert comparison["matched_seed_count"] == 2

        assert comparison["matched_observations"]

    json.dumps(
        report,
        allow_nan=False,
    )

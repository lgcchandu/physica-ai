"""Controlled integration tests for PhysicaAI P02."""

import json
from pathlib import Path

import numpy as np
import pytest

from datasets.sampling import ParameterSpec

from experiments.frequency_convergence_study import (
    FrequencyConvergenceProtocol,
    create_pilot_frequency_protocol,
    create_full_frequency_protocol,
    generate_frequency_designs,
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
    analyze_frequency_results,
    analyze_sensitivity_results,
    validate_matched_observations,
)


ROOT = Path(__file__).resolve().parents[1]

PARAMETER_NAMES = (
    "resistance_ohm",
    "inductance_h",
    "capacitance_f",
)


@pytest.fixture(scope="module")
def specifications():
    configuration = json.loads(
        (ROOT / "configs/rf_dataset.json").read_text(
            encoding="utf-8"
        )
    )

    return [
        ParameterSpec(
            name=name,
            minimum=configuration["parameters"][name]["minimum"],
            maximum=configuration["parameters"][name]["maximum"],
            scale=configuration["parameters"][name]["scale"],
            unit=configuration["parameters"][name]["unit"],
        )
        for name in PARAMETER_NAMES
    ]


@pytest.fixture(scope="module")
def frequency_records(specifications):
    protocol = create_pilot_frequency_protocol()

    records = []

    for result in iter_frequency_convergence_results(
        protocol,
        specifications,
    ):
        records.extend(result["records"])

    return records


@pytest.fixture(scope="module")
def sensitivity_records(specifications):
    protocol = create_pilot_sensitivity_protocol()

    records = []

    for result in iter_parameter_sensitivity_results(
        protocol,
        specifications,
    ):
        records.extend(result["records"])

    return records


def test_pilot_frequency_workload():
    protocol = create_pilot_frequency_protocol()

    assert protocol.design_count == 4
    assert protocol.reference_response_count == 12
    assert protocol.comparison_count == 36


def test_full_frequency_workload():
    protocol = create_full_frequency_protocol()

    assert protocol.design_count == 80
    assert protocol.reference_response_count == 240
    assert protocol.comparison_count == 1680


def test_pilot_sensitivity_workload():
    protocol = create_pilot_sensitivity_protocol()

    assert protocol.sensitivity_case_count == 36
    assert protocol.comparison_count == 108
    assert protocol.solver_response_count == 288


def test_full_sensitivity_workload():
    protocol = create_full_sensitivity_protocol()

    assert protocol.sensitivity_case_count == 720
    assert protocol.comparison_count == 2160
    assert protocol.solver_response_count == 5760


def test_invalid_sobol_design_count():
    with pytest.raises(ValueError):
        FrequencyConvergenceProtocol(
            design_count_per_seed=3
        )


def test_diagnostic_design_reproducibility(specifications):
    protocol = create_pilot_frequency_protocol()

    first = generate_frequency_designs(
        protocol,
        specifications,
    )

    second = generate_frequency_designs(
        protocol,
        specifications,
    )

    np.testing.assert_array_equal(
        first["unit_samples"],
        second["unit_samples"],
    )

    np.testing.assert_array_equal(
        first["physical_samples"],
        second["physical_samples"],
    )

    assert (
        first["physical_samples_sha256"]
        == second["physical_samples_sha256"]
    )


def test_diagnostic_design_bounds(specifications):
    protocol = create_pilot_frequency_protocol()

    designs = generate_frequency_designs(
        protocol,
        specifications,
    )

    samples = designs["physical_samples"]

    for index, specification in enumerate(
        specifications
    ):
        assert np.all(
            samples[:, index] >= specification.minimum
        )

        assert np.all(
            samples[:, index] <= specification.maximum
        )


def test_frequency_record_validation(frequency_records):
    result = validate_frequency_study_records(
        create_pilot_frequency_protocol(),
        frequency_records,
    )

    assert result["passed"]
    assert result["comparison_count"] == 36
    assert result["matched_design_count"] == 4


def test_sensitivity_record_validation(sensitivity_records):
    result = validate_sensitivity_study_records(
        create_pilot_sensitivity_protocol(),
        sensitivity_records,
    )

    assert result["passed"]
    assert result["comparison_count"] == 108
    assert result["matched_design_count"] == 4


def test_missing_frequency_record_rejected(frequency_records):
    with pytest.raises(ValueError):
        validate_frequency_study_records(
            create_pilot_frequency_protocol(),
            frequency_records[:-1],
        )


def test_duplicate_sensitivity_record_rejected(
    sensitivity_records,
):
    records = list(sensitivity_records)

    records[-1] = records[0]

    with pytest.raises(ValueError):
        validate_sensitivity_study_records(
            create_pilot_sensitivity_protocol(),
            records,
        )


def test_frequency_and_sensitivity_designs_match(
    frequency_records,
    sensitivity_records,
):
    def design_mapping(records):
        mapping = {}

        for record in records:
            key = (
                record["seed"],
                record["design_id"],
            )

            parameters = record["parameters"]

            if key in mapping:
                assert mapping[key] == parameters
            else:
                mapping[key] = parameters

        return mapping

    assert design_mapping(
        frequency_records
    ) == design_mapping(
        sensitivity_records
    )


def test_frequency_statistical_integration(frequency_records):
    result = analyze_frequency_results(
        frequency_records
    )

    assert result["record_count"] == 36
    assert result["paired_comparison_count"] == 24

    for comparison in result["paired_comparisons"]:
        assert comparison["matched_seed_count"] == 2

    json.dumps(result, allow_nan=False)


def test_sensitivity_statistical_integration(
    sensitivity_records,
):
    result = analyze_sensitivity_results(
        sensitivity_records
    )

    assert result["record_count"] == 108
    assert result["paired_comparison_count"] == 72

    for comparison in result["paired_comparisons"]:
        assert comparison["matched_seed_count"] == 2

    json.dumps(result, allow_nan=False)


def test_unmatched_physical_parameters_rejected():
    baseline = [
        {
            "seed": 42,
            "design_id": "design0",
            "parameters": {"resistance_ohm": 50.0},
        }
    ]

    candidate = [
        {
            "seed": 42,
            "design_id": "design0",
            "parameters": {"resistance_ohm": 60.0},
        }
    ]

    with pytest.raises(ValueError):
        validate_matched_observations(
            baseline,
            candidate,
            identity_fields=("seed", "design_id"),
            matched_fields=("parameters",),
        )

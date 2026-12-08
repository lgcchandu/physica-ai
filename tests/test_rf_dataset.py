"""End-to-end RF dataset lifecycle regression tests."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from datasets.rf_dataset import (
    generate_rf_dataset,
)

from datasets.serialization import (
    save_dataset,
    load_dataset,
    dataset_fingerprint,
)

from datasets.ood import (
    generate_ood_dataset,
    build_ood_configuration,
    validate_ood_separation,
)

from datasets.validation import (
    validate_dataset_structure,
    validate_dataset_splits,
    validate_dataset_physics,
    validate_dataset_representation,
    validate_dataset_reference,
    validate_rf_dataset,
)


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def configuration():

    config = json.loads(
        (
            ROOT / "configs/rf_dataset.json"
        ).read_text()
    )

    config["sampling"]["sample_count"] = 16

    config["simulation"]["frequency_points"] = 21

    return config


@pytest.fixture
def ood_configuration():

    return json.loads(
        (
            ROOT / "configs/rf_ood.json"
        ).read_text()
    )


@pytest.fixture
def dataset(configuration):

    return generate_rf_dataset(
        configuration
    )


def test_dataset_dimensions(dataset):

    assert dataset.design_count == 16
    assert dataset.topology_count == 3
    assert dataset.frequency_count == 21
    assert dataset.response_count == 48

    assert dataset.responses.shape == (
        16, 3, 21, 2, 2
    )


def test_dataset_dtype(dataset):

    assert dataset.parameters.dtype == np.float64

    assert dataset.frequency_hz.dtype == np.float64

    assert dataset.responses.dtype == np.complex128


def test_flattened_response_order(dataset):

    flattened = dataset.flattened_responses()

    assert flattened.shape == (
        48, 21, 2, 2
    )

    for design in range(16):

        for topology in range(3):

            index = design * 3 + topology

            np.testing.assert_array_equal(
                flattened[index],
                dataset.responses[design, topology],
            )


def test_flattened_parameters(dataset):

    flattened = dataset.flattened_parameters()

    assert flattened.shape == (48, 3)

    for design in range(16):

        for topology in range(3):

            index = design * 3 + topology

            np.testing.assert_array_equal(
                flattened[index],
                dataset.parameters[design],
            )


def test_topology_indices(dataset):

    np.testing.assert_array_equal(
        dataset.topology_indices(),
        np.tile(np.arange(3), 16),
    )


def test_design_indices(dataset):

    np.testing.assert_array_equal(
        dataset.design_indices(),
        np.repeat(np.arange(16), 3),
    )


def test_structure_validation(dataset):

    result = validate_dataset_structure(
        dataset
    )

    assert result["is_valid"]
    assert result["duplicate_count"] == 0


def test_split_validation(dataset):

    result = validate_dataset_splits(
        dataset
    )

    assert result["is_valid"]
    assert result["overlap_count"] == 0
    assert result["covered_response_count"] == 48


def test_physics_validation(dataset):

    result = validate_dataset_physics(
        dataset
    )

    assert result["is_valid"]
    assert result["passivity_violations"] == 0
    assert result["reciprocity_violations"] == 0
    assert result["port_power_violations"] == 0


def test_representation_validation(dataset):

    result = validate_dataset_representation(
        dataset
    )

    assert result["is_valid"]
    assert len(result["comparisons"]) == 4


def test_reference_validation(dataset):

    result = validate_dataset_reference(
        dataset,
        design_count=2,
    )

    assert result["is_valid"]
    assert result["comparison_count"] == 6
    assert result["passed_count"] == 6


def test_complete_dataset_validation(dataset):

    result = validate_rf_dataset(
        dataset,
        reference_design_count=2,
    )

    assert result["is_valid"]


def test_dataset_reproducibility(configuration):

    first = generate_rf_dataset(
        configuration
    )

    second = generate_rf_dataset(
        configuration
    )

    np.testing.assert_array_equal(
        first.parameters,
        second.parameters,
    )

    np.testing.assert_array_equal(
        first.responses,
        second.responses,
    )

    assert dataset_fingerprint(first) == (
        dataset_fingerprint(second)
    )


def test_different_seed_fingerprint(configuration):

    first = generate_rf_dataset(
        configuration
    )

    changed = deepcopy(configuration)

    changed["seed"] = 99

    second = generate_rf_dataset(
        changed
    )

    assert dataset_fingerprint(first) != (
        dataset_fingerprint(second)
    )


def test_response_change_fingerprint(dataset):

    before = dataset_fingerprint(dataset)

    dataset.responses[0, 0, 0, 0, 0] += 0.01

    after = dataset_fingerprint(dataset)

    assert before != after


@pytest.mark.parametrize(
    "compressed",
    [True, False],
)
def test_serialization_roundtrip(
    dataset,
    tmp_path,
    compressed,
):

    manifest = save_dataset(
        dataset,
        tmp_path,
        compressed=compressed,
    )

    loaded = load_dataset(
        tmp_path,
        verify=True,
    )

    np.testing.assert_array_equal(
        dataset.parameters,
        loaded.parameters,
    )

    np.testing.assert_array_equal(
        dataset.frequency_hz,
        loaded.frequency_hz,
    )

    np.testing.assert_array_equal(
        dataset.responses,
        loaded.responses,
    )

    for name in ("train", "validation", "test"):

        np.testing.assert_array_equal(
            getattr(dataset.split, name),
            getattr(loaded.split, name),
        )

    assert dataset_fingerprint(loaded) == (
        manifest["dataset_sha256"]
    )


def test_compression_independent_fingerprint(
    dataset,
    tmp_path,
):

    compressed = save_dataset(
        dataset,
        tmp_path / "compressed",
        compressed=True,
    )

    uncompressed = save_dataset(
        dataset,
        tmp_path / "uncompressed",
        compressed=False,
    )

    assert compressed["dataset_sha256"] == (
        uncompressed["dataset_sha256"]
    )


def test_detect_corrupted_artifact(
    dataset,
    tmp_path,
):

    save_dataset(dataset, tmp_path)

    path = tmp_path / "arrays.npz"

    with path.open("ab") as handle:
        handle.write(b"corruption")

    with pytest.raises(ValueError):
        load_dataset(tmp_path)


def test_detect_metadata_modification(
    dataset,
    tmp_path,
):

    save_dataset(dataset, tmp_path)

    path = tmp_path / "metadata.json"

    metadata = json.loads(
        path.read_text()
    )

    metadata["reference_impedance_ohm"] = 75

    path.write_text(
        json.dumps(metadata)
    )

    with pytest.raises(ValueError):
        load_dataset(tmp_path)


def test_detect_duplicate_parameters(dataset):

    dataset.parameters[1] = (
        dataset.parameters[0]
    )

    with pytest.raises(ValueError):
        validate_dataset_structure(dataset)


def test_detect_nonfinite_response(dataset):

    dataset.responses[0, 0, 0, 0, 0] = np.nan

    with pytest.raises(ValueError):
        validate_dataset_structure(dataset)


def test_detect_out_of_bounds_parameter(dataset):

    dataset.parameters[0, 0] = 1000

    with pytest.raises(ValueError):
        validate_dataset_structure(dataset)


def test_detect_active_response(dataset):

    dataset.responses[0, 0, 0] = (
        np.array(
            [[0, 1.2], [1.2, 0]]
        )
    )

    result = validate_dataset_physics(
        dataset
    )

    assert not result["is_valid"]

    assert result["passivity_violations"] > 0


@pytest.mark.parametrize(
    "scenario",
    [
        "ood_resistance",
        "ood_inductance",
        "ood_capacitance",
        "ood_joint",
    ],
)
def test_ood_generation(
    configuration,
    ood_configuration,
    scenario,
):

    dataset = generate_ood_dataset(
        configuration,
        ood_configuration,
        scenario,
        sample_count=8,
    )

    assert dataset.design_count == 8
    assert dataset.response_count == 24
    assert dataset.split is None

    assert dataset.metadata["evaluation_only"]

    assert dataset.metadata[
        "ood_separation"
    ]["outside_id_fraction"] == 1.0

    assert validate_dataset_structure(
        dataset
    )["is_valid"]

    assert validate_dataset_splits(
        dataset
    )["is_valid"]

    assert validate_dataset_physics(
        dataset
    )["is_valid"]


def test_ood_reference_agreement(
    configuration,
    ood_configuration,
):

    dataset = generate_ood_dataset(
        configuration,
        ood_configuration,
        "ood_joint",
        sample_count=8,
    )

    result = validate_dataset_reference(
        dataset,
        design_count=2,
    )

    assert result["is_valid"]
    assert result["comparison_count"] == 6


def test_ood_serialization(
    configuration,
    ood_configuration,
    tmp_path,
):

    dataset = generate_ood_dataset(
        configuration,
        ood_configuration,
        "ood_resistance",
        sample_count=8,
    )

    save_dataset(dataset, tmp_path)

    loaded = load_dataset(tmp_path)

    assert loaded.split is None

    assert loaded.metadata["evaluation_only"]

    assert dataset_fingerprint(dataset) == (
        dataset_fingerprint(loaded)
    )


def test_ood_does_not_modify_base_configuration(
    configuration,
    ood_configuration,
):

    original = deepcopy(configuration)

    build_ood_configuration(
        configuration,
        ood_configuration,
        "ood_joint",
    )

    assert configuration == original


def test_reject_overlapping_ood_bounds(
    configuration,
    ood_configuration,
):

    changed = deepcopy(
        ood_configuration
    )

    changed["scenarios"]["ood_resistance"][
        "parameter_overrides"
    ]["resistance_ohm"] = {
        "minimum": 50,
        "maximum": 150,
    }

    with pytest.raises(ValueError):

        build_ood_configuration(
            configuration,
            changed,
            "ood_resistance",
        )


def test_reject_ood_training_indices(
    configuration,
    ood_configuration,
):

    dataset = generate_ood_dataset(
        configuration,
        ood_configuration,
        "ood_resistance",
        sample_count=8,
    )

    with pytest.raises(ValueError):
        dataset.response_indices("train")


def test_reject_invalid_ood_separation(
    configuration,
    ood_configuration,
):

    dataset = generate_ood_dataset(
        configuration,
        ood_configuration,
        "ood_resistance",
        sample_count=8,
    )

    dataset.parameters[0, 0] = 50

    with pytest.raises(ValueError):

        validate_ood_separation(
            dataset,
            configuration,
            ["resistance_ohm"],
        )

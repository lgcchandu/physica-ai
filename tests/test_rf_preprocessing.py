"""RF preprocessing and controlled leakage regression tests."""

import hashlib
import json

from types import SimpleNamespace

import numpy as np
import pytest

import datasets.preprocessing as preprocessing

from datasets.preprocessing import (
    RFPreprocessor,
    fingerprint_json,
)

from datasets.features import (
    RAW_FEATURE_NAMES,
    build_features,
)


def fixture_fingerprint(dataset):

    digest = hashlib.sha256()

    digest.update(
        dataset.parameters.tobytes()
    )

    digest.update(
        dataset.responses.tobytes()
    )

    if dataset.split is not None:

        for partition in (
            "train",
            "validation",
            "test",
        ):

            digest.update(
                getattr(
                    dataset.split,
                    partition,
                ).tobytes()
            )

    return digest.hexdigest()


@pytest.fixture
def dataset(monkeypatch):

    rng = np.random.default_rng(42)

    parameters = np.column_stack(
        (
            rng.uniform(1, 100, 20),
            rng.uniform(10e-9, 500e-9, 20),
            rng.uniform(10e-12, 500e-12, 20),
        )
    )

    responses = (
        rng.uniform(
            -0.3,
            0.3,
            size=(20, 3, 11, 2, 2),
        )
        + 1j * rng.uniform(
            -0.3,
            0.3,
            size=(20, 3, 11, 2, 2),
        )
    )

    dataset = SimpleNamespace(
        parameters=parameters,
        responses=responses,
        parameter_names=RAW_FEATURE_NAMES,
        topologies=(
            "lowpass",
            "highpass",
            "bandpass",
        ),
        frequency_hz=np.geomspace(
            1e6,
            1e9,
            11,
        ),
        frequency_count=11,
        design_count=20,
        response_count=60,
        metadata={
            "dataset_id": "unit-test",
            "evaluation_only": False,
        },
        split=SimpleNamespace(
            train=np.arange(14),
            validation=np.arange(14, 17),
            test=np.arange(17, 20),
        ),
    )

    monkeypatch.setattr(
        preprocessing,
        "dataset_fingerprint",
        fixture_fingerprint,
    )

    return dataset


@pytest.mark.parametrize(
    "feature_set,dimension",
    [
        ("raw", 6),
        ("log", 6),
        ("physics", 9),
    ],
)
def test_preprocessor_dimensions(
    dataset,
    feature_set,
    dimension,
):

    processor = RFPreprocessor.fit(
        dataset,
        feature_set=feature_set,
    )

    transformed = processor.transform(
        dataset.parameters[:3],
        "lowpass",
    )

    assert processor.input_dimension == dimension

    assert transformed.shape == (
        3,
        dimension,
    )

    assert transformed.dtype == np.float32


@pytest.mark.parametrize(
    "feature_set",
    ["raw", "log", "physics"],
)
def test_fit_uses_training_only(
    dataset,
    feature_set,
):

    processor = RFPreprocessor.fit(
        dataset,
        feature_set=feature_set,
    )

    expected = build_features(
        dataset.parameters[
            dataset.split.train
        ],
        feature_set,
    )

    np.testing.assert_allclose(
        processor.normalizer.mean,
        expected.mean(axis=0),
    )

    np.testing.assert_allclose(
        processor.normalizer.scale,
        expected.std(axis=0),
    )

    assert processor.normalizer.training_count == 14


@pytest.mark.parametrize(
    "feature_set",
    ["raw", "log", "physics"],
)
def test_held_out_parameters_do_not_affect_fit(
    dataset,
    feature_set,
):

    original = RFPreprocessor.fit(
        dataset,
        feature_set=feature_set,
    )

    dataset.parameters[
        dataset.split.validation
    ] *= 100.0

    dataset.parameters[
        dataset.split.test
    ] *= 100.0

    modified = RFPreprocessor.fit(
        dataset,
        feature_set=feature_set,
    )

    assert (
        original.normalizer.snapshot()
        == modified.normalizer.snapshot()
    )

    assert (
        original.source_dataset_sha256
        != modified.source_dataset_sha256
    )


def test_response_targets_do_not_affect_fit(
    dataset,
):

    original = RFPreprocessor.fit(dataset)

    dataset.responses[:] *= 10.0

    modified = RFPreprocessor.fit(dataset)

    assert (
        original.normalizer.snapshot()
        == modified.normalizer.snapshot()
    )


def test_training_changes_affect_fit(dataset):

    original = RFPreprocessor.fit(dataset)

    dataset.parameters[
        dataset.split.train,
        0,
    ] *= 2.0

    modified = RFPreprocessor.fit(dataset)

    assert not np.array_equal(
        original.normalizer.mean,
        modified.normalizer.mean,
    )


def test_ood_fitting_rejected(dataset):

    dataset.metadata[
        "evaluation_only"
    ] = True

    with pytest.raises(ValueError):

        RFPreprocessor.fit(dataset)


def test_missing_split_rejected(dataset):

    dataset.split = None

    with pytest.raises(ValueError):

        RFPreprocessor.fit(dataset)


def test_empty_training_split_rejected(dataset):

    dataset.split.train = np.array(
        [],
        dtype=np.int64,
    )

    with pytest.raises(ValueError):

        RFPreprocessor.fit(dataset)


def test_parameter_order_rejected(dataset):

    dataset.parameter_names = tuple(
        reversed(RAW_FEATURE_NAMES)
    )

    with pytest.raises(ValueError):

        RFPreprocessor.fit(dataset)


def test_source_verification(dataset):

    processor = RFPreprocessor.fit(dataset)

    assert processor.verify_training_source(
        dataset
    )


def test_modified_source_rejected(dataset):

    processor = RFPreprocessor.fit(dataset)

    dataset.parameters[0, 0] *= 2

    with pytest.raises(ValueError):

        processor.verify_training_source(
            dataset
        )


def test_serialization_roundtrip(
    dataset,
    tmp_path,
):

    processor = RFPreprocessor.fit(dataset)

    path = processor.save(
        tmp_path / "preprocessor.json"
    )

    restored = RFPreprocessor.load(path)

    assert restored.snapshot() == processor.snapshot()

    assert restored.fingerprint == processor.fingerprint

    np.testing.assert_array_equal(
        restored.transform(
            dataset.parameters,
            "lowpass",
        ),
        processor.transform(
            dataset.parameters,
            "lowpass",
        ),
    )


def test_corrupted_serialization_rejected(
    dataset,
    tmp_path,
):

    processor = RFPreprocessor.fit(dataset)

    path = processor.save(
        tmp_path / "preprocessor.json"
    )

    payload = json.loads(
        path.read_text()
    )

    payload["preprocessor"][
        "normalizer"
    ]["mean"][0] += 1.0

    path.write_text(
        json.dumps(payload)
    )

    with pytest.raises(ValueError):

        RFPreprocessor.load(path)


def test_invalid_metadata_rejected(
    dataset,
    tmp_path,
):

    processor = RFPreprocessor.fit(dataset)

    path = processor.save(
        tmp_path / "preprocessor.json"
    )

    payload = json.loads(
        path.read_text()
    )

    payload["preprocessor"][
        "fit_scope"
    ] = "all_data"

    payload["sha256"] = fingerprint_json(
        payload["preprocessor"]
    )

    path.write_text(
        json.dumps(payload)
    )

    with pytest.raises(ValueError):

        RFPreprocessor.load(path)


def test_deterministic_preprocessing(dataset):

    first = RFPreprocessor.fit(dataset)
    second = RFPreprocessor.fit(dataset)

    assert first.fingerprint == second.fingerprint

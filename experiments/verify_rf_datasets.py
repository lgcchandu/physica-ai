"""Post-generation verification of RF dataset artifacts."""

import argparse
import json
from pathlib import Path

import numpy as np

from datasets.serialization import (
    load_dataset,
    dataset_fingerprint,
    write_json,
)

from datasets.validation import (
    validate_dataset_structure,
    validate_dataset_splits,
    validate_dataset_physics,
    validate_dataset_representation,
)

from datasets.ood import (
    validate_ood_separation,
)


def read_json(path):

    return json.loads(
        Path(path).read_text(
            encoding="utf-8"
        )
    )


def verify_artifacts(root):

    root = Path(root)

    configuration = read_json(
        root / "configuration.json"
    )

    summary = read_json(
        root / "summary.json"
    )

    mode = configuration["mode"]

    if mode not in ("pilot", "full"):
        raise ValueError("Invalid experiment mode.")

    assert summary["mode"] == mode

    pilot = mode == "pilot"

    expected_id_count = 32 if pilot else 4096

    expected_ood_count = 8 if pilot else 512

    expected_frequency_count = 51 if pilot else 201

    expected_total_designs = (
        64 if pilot else 6144
    )

    expected_total_responses = (
        192 if pilot else 18432
    )

    expected_names = [
        "in_distribution",
        "ood_resistance",
        "ood_inductance",
        "ood_capacitance",
        "ood_joint",
    ]

    assert set(summary["datasets"]) == set(
        expected_names
    )

    results = []

    id_parameters = None

    for name in expected_names:

        dataset = load_dataset(
            root / name,
            verify=True,
        )

        recorded = summary["datasets"][name]

        expected_count = (
            expected_id_count
            if name == "in_distribution"
            else expected_ood_count
        )

        assert dataset.design_count == expected_count
        assert dataset.topology_count == 3

        assert dataset.frequency_count == (
            expected_frequency_count
        )

        assert dataset.responses.shape == (
            expected_count,
            3,
            expected_frequency_count,
            2,
            2,
        )

        assert dataset.responses.dtype == np.complex128

        np.testing.assert_allclose(
            dataset.frequency_hz,
            np.geomspace(
                1e6,
                1e9,
                expected_frequency_count,
            ),
            rtol=1e-14,
            atol=0,
        )

        actual_fingerprint = dataset_fingerprint(
            dataset
        )

        assert actual_fingerprint == recorded[
            "dataset_sha256"
        ]

        structure = validate_dataset_structure(
            dataset
        )

        splits = validate_dataset_splits(
            dataset
        )

        physics = validate_dataset_physics(
            dataset
        )

        representation = validate_dataset_representation(
            dataset
        )

        assert structure["is_valid"]
        assert splits["is_valid"]
        assert physics["is_valid"]
        assert representation["is_valid"]

        assert recorded["physical_validation"] == physics

        for actual, stored in zip(
            representation["comparisons"],
            recorded["representation_validation"][
                "comparisons"
            ],
        ):

            assert actual["representation"] == (
                stored["representation"]
            )

            assert actual["dtype"] == stored["dtype"]

            for metric in (
                "maximum_absolute_error",
                "mean_absolute_error",
                "rmse",
                "relative_l2_error",
            ):

                np.testing.assert_allclose(
                    actual[metric],
                    stored[metric],
                    rtol=1e-10,
                    atol=1e-15,
                )

        if name == "in_distribution":

            assert dataset.split is not None

            id_parameters = {
                tuple(row)
                for row in dataset.parameters
            }

            expected_splits = (
                (24, 4, 4)
                if pilot
                else (2868, 614, 614)
            )

            actual_splits = (
                dataset.split.train.size,
                dataset.split.validation.size,
                dataset.split.test.size,
            )

            assert actual_splits == expected_splits

        else:

            assert dataset.split is None

            assert dataset.metadata[
                "evaluation_only"
            ]

            scenario = configuration[
                "ood_configuration"
            ]["scenarios"][name]

            separation = validate_ood_separation(
                dataset,
                configuration["id_configuration"],
                scenario["parameter_overrides"],
            )

            assert separation[
                "outside_id_fraction"
            ] == 1.0

            ood_parameters = {
                tuple(row)
                for row in dataset.parameters
            }

            assert not id_parameters.intersection(
                ood_parameters
            )

        results.append(
            {
                "dataset": name,
                "design_count": dataset.design_count,
                "response_count": dataset.response_count,
                "frequency_count": dataset.frequency_count,
                "complex_element_count": (
                    dataset.complex_element_count
                ),
                "dataset_sha256": actual_fingerprint,
                "structure_passed": True,
                "splits_passed": True,
                "physics_passed": True,
                "representation_passed": True,
                "fingerprint_passed": True,
            }
        )

        del dataset

    total_designs = sum(
        item["design_count"]
        for item in results
    )

    total_responses = sum(
        item["response_count"]
        for item in results
    )

    total_elements = sum(
        item["complex_element_count"]
        for item in results
    )

    assert total_designs == expected_total_designs

    assert total_responses == expected_total_responses

    assert total_designs == summary["total_design_count"]

    assert total_responses == summary["total_response_count"]

    assert total_elements == summary[
        "total_complex_element_count"
    ]

    assert summary["total_frequency_evaluations"] == (
        total_responses * expected_frequency_count
    )

    assert summary["total_reference_comparisons"] == (
        30 if pilot else 120
    )

    reproducibility = read_json(
        root / "reproducibility.json"
    )

    assert reproducibility["passed"]

    assert reproducibility["first_sha256"] == (
        reproducibility["second_sha256"]
    )

    verification = {
        "mode": mode,
        "dataset_count": len(results),
        "total_design_count": total_designs,
        "total_response_count": total_responses,
        "total_complex_element_count": total_elements,
        "all_checks_passed": True,
        "datasets": results,
    }

    write_json(
        root / "artifact_verification.json",
        verification,
    )

    print(
        json.dumps(
            verification,
            indent=2,
        )
    )

    return verification


def main():

    parser = argparse.ArgumentParser(
        description="Verify saved RF dataset artifacts."
    )

    parser.add_argument(
        "--input-dir",
        required=True,
    )

    args = parser.parse_args()

    verify_artifacts(
        args.input_dir
    )


if __name__ == "__main__":
    main()

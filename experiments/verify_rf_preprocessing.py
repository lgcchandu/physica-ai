"""Post-experiment RF preprocessing artifact verification."""

import argparse
import json
from pathlib import Path

import numpy as np

from datasets.preprocessing import (
    RFPreprocessor,
)

from datasets.preprocessing_validation import (
    require,
    validate_normalization,
)

from datasets.serialization import (
    dataset_fingerprint,
    write_json,
)

from experiments.preprocess_rf_dataset import (
    load_experiment_dataset,
    OOD_NAMES,
)


def read_json(path):

    return json.loads(
        Path(path).read_text(
            encoding="utf-8"
        )
    )


def verify_experiment(
    dataset_root,
    input_dir,
):

    input_dir = Path(input_dir)

    summary = read_json(
        input_dir / "summary.json"
    )

    config = read_json(
        input_dir / "configuration.json"
    )

    require(
        summary["experiment_id"]
        == "RF-PREPROCESSING-V1",
        "Unexpected experiment identifier.",
    )

    require(
        summary["mode"] in ("pilot", "full"),
        "Unexpected experiment mode.",
    )

    require(
        summary["all_checks_passed"] is True,
        "Experiment reported failed checks.",
    )

    pilot = summary["mode"] == "pilot"

    dataset = load_experiment_dataset(
        dataset_root,
        "in_distribution",
        pilot,
    )

    require(
        dataset_fingerprint(dataset)
        == summary["source_dataset_sha256"],
        "Source dataset fingerprint mismatch.",
    )

    require(
        summary["dataset_fingerprints"][
            "in_distribution"
        ]
        == dataset_fingerprint(dataset),
        "ID fingerprint record mismatch.",
    )

    expected_counts = {
        partition: int(
            getattr(
                dataset.split,
                partition,
            ).size
            * dataset.topology_count
        )
        for partition in (
            "train",
            "validation",
            "test",
        )
    }

    for name in OOD_NAMES:

        ood = load_experiment_dataset(
            dataset_root,
            name,
            pilot,
        )

        require(
            dataset_fingerprint(ood)
            == summary["dataset_fingerprints"][name],
            f"OOD fingerprint mismatch: {name}",
        )

        expected_counts[name] = (
            ood.response_count
        )

        del ood

    verified = {}

    for feature_set in config["feature_sets"]:

        saved = RFPreprocessor.load(
            input_dir
            / "preprocessors"
            / f"{feature_set}.json"
        )

        independently_fitted = (
            RFPreprocessor.fit(
                dataset,
                feature_set=feature_set,
            )
        )

        require(
            saved.snapshot()
            == independently_fitted.snapshot(),
            "Independently fitted statistics differ.",
        )

        require(
            saved.fingerprint
            == independently_fitted.fingerprint,
            "Refitted fingerprint mismatch.",
        )

        normalization = validate_normalization(
            dataset,
            saved,
        )

        recorded = summary[
            "feature_results"
        ][feature_set]

        require(
            recorded["serialization"]["fingerprint"]
            == saved.fingerprint,
            "Recorded preprocessor fingerprint mismatch.",
        )

        require(
            set(recorded["partitions"])
            == set(expected_counts),
            "Incomplete partition audit.",
        )

        for name, expected in (
            expected_counts.items()
        ):

            result = recorded[
                "partitions"
            ][name]

            require(
                result["sample_count"] == expected,
                "Recorded sample count mismatch.",
            )

            require(
                result["duplicate_sample_count"] == 0,
                "Recorded duplicate samples.",
            )

            require(
                result["complete_sample_coverage"],
                "Incomplete sample coverage.",
            )

            require(
                result["deterministic_order"],
                "Nonreproducible DataLoader order.",
            )

            require(
                result[
                    "maximum_reconstruction_error"
                ] <= 1e-7,
                "Reconstruction tolerance exceeded.",
            )

            require(
                result["complex_element_count"]
                == expected
                * dataset.frequency_count
                * 4,
                "Complex element count mismatch.",
            )

        verified[feature_set] = {
            "fingerprint": saved.fingerprint,
            "independent_refit_passed": True,
            "normalization": normalization,
            "partition_report_checks_passed": True,
        }

    figure_dir = input_dir / "figures"

    png_files = sorted(
        figure_dir.glob("*.png")
    )

    pdf_files = sorted(
        figure_dir.glob("*.pdf")
    )

    require(
        len(png_files) == 5,
        "Missing PNG research figures.",
    )

    require(
        len(pdf_files) == 5,
        "Missing PDF research figures.",
    )

    require(
        {path.stem for path in png_files}
        == {path.stem for path in pdf_files},
        "PNG and PDF figure names differ.",
    )

    for path in png_files:

        with path.open("rb") as stream:

            require(
                stream.read(8)
                == b"\x89PNG\r\n\x1a\n",
                f"Invalid PNG signature: {path.name}",
            )

    for path in pdf_files:

        with path.open("rb") as stream:

            require(
                stream.read(5) == b"%PDF-",
                f"Invalid PDF signature: {path.name}",
            )

    expected_sample_checks = (
        sum(expected_counts.values())
        * len(verified)
    )

    require(
        summary["sample_checks"]
        == expected_sample_checks,
        "Aggregate sample check count mismatch.",
    )

    require(
        summary["complex_element_checks"]
        == expected_sample_checks
        * dataset.frequency_count
        * 4,
        "Aggregate complex element count mismatch.",
    )

    require(
        summary["partition_check_count"]
        == len(expected_counts) * len(verified),
        "Aggregate partition check count mismatch.",
    )

    verification = {
        "experiment_id": summary[
            "experiment_id"
        ],
        "mode": summary["mode"],
        "all_checks_passed": True,
        "dataset_fingerprints_verified": 5,
        "independent_preprocessor_refits": len(
            verified
        ),
        "partition_report_checks": (
            len(expected_counts) * len(verified)
        ),
        "sample_checks": expected_sample_checks,
        "png_count": len(png_files),
        "pdf_count": len(pdf_files),
        "feature_results": verified,
        "verification_scope": (
            "dataset fingerprints, independent "
            "preprocessor refits, recorded partition "
            "metrics and figure file signatures"
        ),
    }

    write_json(
        input_dir / "artifact_verification.json",
        verification,
    )

    print(
        json.dumps(
            verification,
            indent=2,
            allow_nan=False,
        )
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset-root",
        required=True,
    )

    parser.add_argument(
        "--input-dir",
        required=True,
    )

    arguments = parser.parse_args()

    verify_experiment(
        arguments.dataset_root,
        arguments.input_dir,
    )


if __name__ == "__main__":

    main()

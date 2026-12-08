"""RF-PREPROCESSING-V1 experimental runner."""

import argparse
import json
import platform
import subprocess
from pathlib import Path

import numpy as np
import scipy
import torch
import matplotlib

from datasets.analysis import (
    analyze_training_dataset,
    training_design_indices,
)

from datasets.registry import (
    load_registered_dataset,
)

from datasets.serialization import (
    load_dataset,
    dataset_fingerprint,
    write_json,
)

from datasets.validation import (
    validate_dataset_structure,
    validate_dataset_splits,
)

from datasets.preprocessing import (
    RFPreprocessor,
)

from datasets.preprocessing_validation import (
    require,
    validate_normalization,
    validate_partition_isolation,
    validate_dataloader,
    validate_serialization,
)

from datasets.representation import (
    encode_response,
)

from datasets.targets import (
    encode_complex_response,
    target_metadata,
)

from evaluation.rf_visualization import (
    generate_eda_figures,
)


ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = (
    ROOT / "configs/rf_preprocessing.json"
)

OOD_NAMES = (
    "ood_resistance",
    "ood_inductance",
    "ood_capacitance",
    "ood_joint",
)

EXPERIMENT_ID = "RF-PREPROCESSING-V1"


def load_configuration():

    config = json.loads(
        CONFIG_PATH.read_text(
            encoding="utf-8"
        )
    )

    require(
        config["schema_version"] == "1.0",
        "Unsupported configuration schema.",
    )

    require(
        config["experiment_id"] == EXPERIMENT_ID,
        "Unexpected experiment identifier.",
    )

    require(
        config["feature_sets"]
        == ["raw", "log", "physics"],
        "Unexpected feature configuration.",
    )

    require(
        config["normalization"]["fit_scope"]
        == "training_only",
        "Invalid normalization scope.",
    )

    require(
        config["targets"]["channel_order"]
        == target_metadata()["channel_names"],
        "Target channel configuration mismatch.",
    )

    require(
        config["targets"]["normalize"] is False,
        "Unexpected target normalization.",
    )

    require(
        config["dataloader"]["drop_last"] is False,
        "Incomplete batches must be preserved.",
    )

    return config


def environment_snapshot():

    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        text=True,
    ).strip()

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "torch": torch.__version__,
        "matplotlib": matplotlib.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "git_commit": commit,
        "torch_threads": torch.get_num_threads(),
        "device": "cpu",
    }


def load_experiment_dataset(
    root,
    name,
    pilot,
):

    if pilot:

        dataset = load_dataset(
            Path(root) / name,
            verify=True,
        )

        validate_dataset_structure(dataset)
        validate_dataset_splits(dataset)

        expected_designs = (
            32
            if name == "in_distribution"
            else 8
        )

        require(
            dataset.design_count
            == expected_designs,
            "Unexpected pilot design count.",
        )

        require(
            dataset.frequency_count == 51,
            "Unexpected pilot frequency count.",
        )

        require(
            dataset.metadata.get(
                "evaluation_only",
                False,
            )
            == (name != "in_distribution"),
            "Unexpected pilot evaluation policy.",
        )

    else:

        dataset = load_registered_dataset(
            root,
            name=name,
            purpose="evaluation",
        )

        require(
            dataset.frequency_count == 201,
            "Unexpected full frequency count.",
        )

    require(
        tuple(dataset.topologies)
        == (
            "lowpass",
            "highpass",
            "bandpass",
        ),
        "Unexpected topology order.",
    )

    return dataset


def validate_channel_compatibility(dataset):

    indices = training_design_indices(
        dataset
    )

    reference = dataset.responses[
        indices[:2]
    ]

    grouped = encode_response(
        reference,
        representation="real_imag",
        dtype=np.float32,
    )

    interleaved = encode_complex_response(
        reference,
        dtype=np.float32,
    )

    reordered = grouped[
        ...,
        [0, 4, 1, 5, 2, 6, 3, 7],
    ]

    require(
        np.array_equal(
            reordered,
            interleaved,
        ),
        "Stage 5 and Stage 6 channel layouts disagree.",
    )

    return {
        "passed": True,
        "stage_5_layout": "grouped",
        "stage_6_layout": "interleaved",
        "reordering": [
            0, 4, 1, 5, 2, 6, 3, 7
        ],
        "checked_design_count": int(
            min(2, indices.size)
        ),
    }


def verify_frozen_processor(
    processor,
    original_snapshot,
):

    require(
        processor.snapshot()
        == original_snapshot,
        "Preprocessing statistics changed during evaluation.",
    )


def run_experiment(
    dataset_root,
    output_dir,
    pilot=False,
):

    config = load_configuration()

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    torch.set_num_threads(1)

    seed = config["dataloader"]["seed"]

    torch.manual_seed(seed)
    np.random.seed(seed)

    validation_config = config["validation"]
    loader_config = config["dataloader"]

    write_json(
        output_dir / "configuration.json",
        config,
    )

    write_json(
        output_dir / "environment.json",
        environment_snapshot(),
    )

    dataset = load_experiment_dataset(
        dataset_root,
        "in_distribution",
        pilot,
    )

    source_fingerprint = dataset_fingerprint(
        dataset
    )

    partition_validation = (
        validate_partition_isolation(dataset)
    )

    channel_validation = (
        validate_channel_compatibility(dataset)
    )

    write_json(
        output_dir / "partition_validation.json",
        partition_validation,
    )

    write_json(
        output_dir / "channel_validation.json",
        channel_validation,
    )

    analysis = analyze_training_dataset(
        dataset
    )

    write_json(
        output_dir / "training_eda.json",
        analysis,
    )

    figures = generate_eda_figures(
        dataset,
        output_dir / "figures",
    )

    write_json(
        output_dir / "figure_manifest.json",
        figures,
    )

    figure_files = sorted(
        path
        for path in (
            output_dir / "figures"
        ).iterdir()
        if path.is_file()
    )

    require(
        len(figure_files) == 10,
        "Unexpected research figure count.",
    )

    require(
        sum(
            path.suffix == ".png"
            for path in figure_files
        ) == 5,
        "Expected five PNG figures.",
    )

    require(
        sum(
            path.suffix == ".pdf"
            for path in figure_files
        ) == 5,
        "Expected five PDF figures.",
    )

    processors = {}
    frozen_snapshots = {}
    results = {}

    dataset_fingerprints = {
        "in_distribution": source_fingerprint
    }

    for feature_set in config["feature_sets"]:

        print(
            f"Fitting feature set: {feature_set}",
            flush=True,
        )

        processor = RFPreprocessor.fit(
            dataset,
            feature_set=feature_set,
        )

        processors[feature_set] = processor

        frozen_snapshots[feature_set] = (
            processor.snapshot()
        )

        normalization = validate_normalization(
            dataset,
            processor,
            mean_tolerance=validation_config[
                "normalized_mean_tolerance"
            ],
            std_tolerance=validation_config[
                "normalized_std_tolerance"
            ],
        )

        serialization = validate_serialization(
            dataset,
            processor,
            output_dir
            / "preprocessors"
            / f"{feature_set}.json",
        )

        results[feature_set] = {
            "normalization": normalization,
            "serialization": serialization,
            "partitions": {},
        }

        for partition in (
            "train",
            "validation",
            "test",
        ):

            print(
                f"Auditing {feature_set}/{partition}",
                flush=True,
            )

            results[feature_set][
                "partitions"
            ][partition] = validate_dataloader(
                dataset,
                processor,
                partition,
                batch_size=loader_config[
                    "batch_size"
                ],
                seed=seed,
                num_workers=loader_config[
                    "num_workers"
                ],
                reconstruction_tolerance=(
                    validation_config[
                        "target_reconstruction_tolerance"
                    ]
                ),
            )

            verify_frozen_processor(
                processor,
                frozen_snapshots[feature_set],
            )

    # OOD data is transformed using frozen ID
    # training statistics. No OOD fitting occurs.

    for name in OOD_NAMES:

        ood = load_experiment_dataset(
            dataset_root,
            name,
            pilot,
        )

        dataset_fingerprints[name] = (
            dataset_fingerprint(ood)
        )

        require(
            np.array_equal(
                ood.frequency_hz,
                dataset.frequency_hz,
            ),
            "OOD frequency grid mismatch.",
        )

        require(
            ood.split is None,
            "OOD dataset has split assignments.",
        )

        for feature_set, processor in (
            processors.items()
        ):

            print(
                f"Auditing {feature_set}/{name}",
                flush=True,
            )

            results[feature_set][
                "partitions"
            ][name] = validate_dataloader(
                ood,
                processor,
                "ood",
                batch_size=loader_config[
                    "batch_size"
                ],
                seed=seed,
                num_workers=loader_config[
                    "num_workers"
                ],
                reconstruction_tolerance=(
                    validation_config[
                        "target_reconstruction_tolerance"
                    ]
                ),
            )

            verify_frozen_processor(
                processor,
                frozen_snapshots[feature_set],
            )

        del ood

    all_partition_results = [
        partition
        for feature_result in results.values()
        for partition in feature_result[
            "partitions"
        ].values()
    ]

    maximum_error = max(
        result[
            "maximum_reconstruction_error"
        ]
        for result in all_partition_results
    )

    sample_checks = sum(
        result["sample_count"]
        for result in all_partition_results
    )

    complex_element_checks = sum(
        result["complex_element_count"]
        for result in all_partition_results
    )

    summary = {
        "experiment_id": EXPERIMENT_ID,
        "mode": (
            "pilot" if pilot else "full"
        ),
        "measurement_type": (
            "computational_preprocessing_validation"
        ),
        "source_dataset_sha256": (
            source_fingerprint
        ),
        "dataset_fingerprints": (
            dataset_fingerprints
        ),
        "training_design_count": int(
            dataset.split.train.size
        ),
        "frequency_count": (
            dataset.frequency_count
        ),
        "feature_set_count": len(processors),
        "partition_check_count": len(
            all_partition_results
        ),
        "sample_checks": sample_checks,
        "complex_element_checks": (
            complex_element_checks
        ),
        "maximum_reconstruction_error": (
            maximum_error
        ),
        "figure_count": len(figure_files),
        "all_checks_passed": True,
        "training_statistics_remained_frozen": True,
        "partition_validation": (
            partition_validation
        ),
        "channel_validation": (
            channel_validation
        ),
        "feature_results": results,
    }

    write_json(
        output_dir / "summary.json",
        summary,
    )

    print(
        json.dumps(
            summary,
            indent=2,
            allow_nan=False,
        ),
        flush=True,
    )

    return summary


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Run RF preprocessing validation."
        )
    )

    parser.add_argument(
        "--dataset-root",
        required=True,
    )

    parser.add_argument(
        "--output-dir",
        required=True,
    )

    parser.add_argument(
        "--pilot",
        action="store_true",
    )

    arguments = parser.parse_args()

    run_experiment(
        dataset_root=arguments.dataset_root,
        output_dir=arguments.output_dir,
        pilot=arguments.pilot,
    )


if __name__ == "__main__":

    main()

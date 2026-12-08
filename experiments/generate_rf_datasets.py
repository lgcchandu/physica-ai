"""Reproducible RF dataset generation and validation."""

import argparse
import gc
import json
import platform
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import scipy
import skrf

from datasets.rf_dataset import (
    generate_rf_dataset,
)

from datasets.ood import (
    generate_ood_dataset,
    validate_ood_separation,
)

from datasets.serialization import (
    save_dataset,
    load_dataset,
    dataset_fingerprint,
    write_json,
)

from datasets.validation import (
    validate_rf_dataset,
)

from datasets.sampling import (
    sample_unit_hypercube,
    sampling_metrics,
)


EXPERIMENT_ID = "RF-DATASET-V1"

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):

    return json.loads(
        Path(path).read_text(
            encoding="utf-8"
        )
    )


def current_commit():

    try:

        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True,
        ).strip()

    except (
        OSError,
        subprocess.CalledProcessError,
    ):

        return None


def process_dataset(
    dataset,
    output_dir,
    reference_design_count,
):
    """Validate, serialize and reload a dataset."""

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    validation = validate_rf_dataset(
        dataset,
        reference_design_count=reference_design_count,
    )

    write_json(
        output_dir / "validation.json",
        validation,
    )

    if not validation["is_valid"]:
        raise RuntimeError(
            f"Dataset validation failed: "
            f"{dataset.metadata['dataset_id']}"
        )

    original_fingerprint = dataset_fingerprint(
        dataset
    )

    manifest = save_dataset(
        dataset,
        output_dir,
        compressed=True,
    )

    loaded = load_dataset(
        output_dir,
        verify=True,
    )

    loaded_fingerprint = dataset_fingerprint(
        loaded
    )

    if original_fingerprint != loaded_fingerprint:
        raise RuntimeError(
            "Serialization fingerprint mismatch."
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

    summary = {
        "dataset_id": dataset.metadata["dataset_id"],
        "design_count": dataset.design_count,
        "topology_count": dataset.topology_count,
        "response_count": dataset.response_count,
        "frequency_count": dataset.frequency_count,
        "frequency_evaluations": (
            dataset.response_count
            * dataset.frequency_count
        ),
        "complex_element_count": (
            dataset.complex_element_count
        ),
        "response_shape": list(
            dataset.responses.shape
        ),
        "response_dtype": str(
            dataset.responses.dtype
        ),
        "raw_response_bytes": int(
            dataset.responses.nbytes
        ),
        "serialized_array_bytes": manifest[
            "files"
        ]["arrays.npz"]["bytes"],
        "dataset_sha256": original_fingerprint,
        "serialization_roundtrip_passed": True,
        "validation_passed": True,
        "evaluation_only": dataset.metadata.get(
            "evaluation_only",
            False,
        ),
        "reference_comparisons": validation[
            "reference"
        ]["comparison_count"],
        "maximum_reference_error": validation[
            "reference"
        ]["maximum_absolute_error"],
        "physical_validation": validation["physics"],
        "representation_validation": validation[
            "representation"
        ],
        "split_validation": validation["splits"],
    }

    write_json(
        output_dir / "summary.json",
        summary,
    )

    del loaded

    gc.collect()

    return summary


def run_experiment(
    output_dir,
    pilot=False,
):

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    base_config = read_json(
        ROOT / "configs/rf_dataset.json"
    )

    ood_config = read_json(
        ROOT / "configs/rf_ood.json"
    )

    config = deepcopy(base_config)

    if pilot:

        config["dataset_id"] += "_pilot"

        config["sampling"]["sample_count"] = 32

        config["simulation"]["frequency_points"] = 51

    reference_design_count = (
        2 if pilot else 8
    )

    ood_sample_count = (
        8
        if pilot
        else ood_config["sample_count_per_scenario"]
    )

    write_json(
        output_dir / "configuration.json",
        {
            "experiment_id": EXPERIMENT_ID,
            "mode": "pilot" if pilot else "full",
            "id_configuration": config,
            "ood_configuration": ood_config,
            "ood_sample_count": ood_sample_count,
            "reference_design_count": reference_design_count,
        },
    )

    write_json(
        output_dir / "environment.json",
        {
            "python": sys.version,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit_rf": skrf.__version__,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "git_commit": current_commit(),
        },
    )

    # Record normalized sampling coverage.

    unit_samples = sample_unit_hypercube(
        sample_count=config["sampling"]["sample_count"],
        dimensions=3,
        method=config["sampling"]["method"],
        seed=config["seed"],
        scramble=config["sampling"]["scramble"],
    )

    coverage = sampling_metrics(
        unit_samples
    )

    write_json(
        output_dir / "sampling_metrics.json",
        coverage,
    )

    # Generate and validate the ID dataset.

    dataset = generate_rf_dataset(
        config
    )

    id_parameters = dataset.parameters.copy()

    summaries = {}

    summaries["in_distribution"] = process_dataset(
        dataset,
        output_dir / "in_distribution",
        reference_design_count,
    )

    del dataset

    gc.collect()

    # Generate the evaluation-only OOD datasets.

    for scenario in ood_config["scenarios"]:

        dataset = generate_ood_dataset(
            config,
            ood_config,
            scenario,
            sample_count=ood_sample_count,
        )

        separation = validate_ood_separation(
            dataset,
            config,
            ood_config["scenarios"][
                scenario
            ]["parameter_overrides"],
        )

        # Check exact parameter overlap with ID designs.

        id_set = {
            tuple(row)
            for row in id_parameters
        }

        ood_set = {
            tuple(row)
            for row in dataset.parameters
        }

        overlap_count = len(
            id_set.intersection(ood_set)
        )

        if overlap_count != 0:
            raise RuntimeError(
                "OOD and ID parameter sets overlap."
            )

        separation["exact_id_overlap_count"] = (
            overlap_count
        )

        summaries[scenario] = process_dataset(
            dataset,
            output_dir / scenario,
            reference_design_count,
        )

        summaries[scenario][
            "ood_separation"
        ] = separation

        write_json(
            output_dir / scenario / "summary.json",
            summaries[scenario],
        )

        del dataset

        gc.collect()

    # Independently regenerate a small ID dataset
    # to verify deterministic generation.

    reproducibility_config = deepcopy(config)

    reproducibility_config[
        "sampling"
    ]["sample_count"] = 16

    reproducibility_config[
        "simulation"
    ]["frequency_points"] = 21

    first = generate_rf_dataset(
        reproducibility_config
    )

    second = generate_rf_dataset(
        reproducibility_config
    )

    first_hash = dataset_fingerprint(first)
    second_hash = dataset_fingerprint(second)

    reproducibility_passed = (
        first_hash == second_hash
    )

    np.testing.assert_array_equal(
        first.responses,
        second.responses,
    )

    if not reproducibility_passed:
        raise RuntimeError(
            "Deterministic regeneration failed."
        )

    reproducibility = {
        "design_count": 16,
        "frequency_count": 21,
        "first_sha256": first_hash,
        "second_sha256": second_hash,
        "passed": reproducibility_passed,
    }

    write_json(
        output_dir / "reproducibility.json",
        reproducibility,
    )

    # Aggregate the experiment results.

    summary = {
        "experiment_id": EXPERIMENT_ID,
        "mode": "pilot" if pilot else "full",
        "measurement_type": "numerical_simulation",
        "dataset_count": len(summaries),
        "total_design_count": sum(
            item["design_count"]
            for item in summaries.values()
        ),
        "total_response_count": sum(
            item["response_count"]
            for item in summaries.values()
        ),
        "total_frequency_evaluations": sum(
            item["frequency_evaluations"]
            for item in summaries.values()
        ),
        "total_complex_element_count": sum(
            item["complex_element_count"]
            for item in summaries.values()
        ),
        "total_raw_response_bytes": sum(
            item["raw_response_bytes"]
            for item in summaries.values()
        ),
        "total_serialized_array_bytes": sum(
            item["serialized_array_bytes"]
            for item in summaries.values()
        ),
        "total_reference_comparisons": sum(
            item["reference_comparisons"]
            for item in summaries.values()
        ),
        "maximum_reference_error": max(
            item["maximum_reference_error"]
            for item in summaries.values()
        ),
        "total_passivity_violations": sum(
            item["physical_validation"][
                "passivity_violations"
            ]
            for item in summaries.values()
        ),
        "total_reciprocity_violations": sum(
            item["physical_validation"][
                "reciprocity_violations"
            ]
            for item in summaries.values()
        ),
        "total_port_power_violations": sum(
            item["physical_validation"][
                "port_power_violations"
            ]
            for item in summaries.values()
        ),
        "all_datasets_valid": all(
            item["validation_passed"]
            for item in summaries.values()
        ),
        "all_serialization_roundtrips_passed": all(
            item["serialization_roundtrip_passed"]
            for item in summaries.values()
        ),
        "reproducibility": reproducibility,
        "datasets": summaries,
    }

    write_json(
        output_dir / "summary.json",
        summary,
    )

    expected_designs = (
        config["sampling"]["sample_count"]
        + len(ood_config["scenarios"])
        * ood_sample_count
    )

    expected_responses = (
        expected_designs
        * len(config["simulation"]["topologies"])
    )

    assert summary["dataset_count"] == 5

    assert summary["total_design_count"] == (
        expected_designs
    )

    assert summary["total_response_count"] == (
        expected_responses
    )

    assert summary["all_datasets_valid"]

    assert summary[
        "all_serialization_roundtrips_passed"
    ]

    assert summary["total_passivity_violations"] == 0
    assert summary["total_reciprocity_violations"] == 0
    assert summary["total_port_power_violations"] == 0

    print(
        json.dumps(
            {
                key: value
                for key, value in summary.items()
                if key != "datasets"
            },
            indent=2,
        )
    )

    return summary


def main():

    parser = argparse.ArgumentParser(
        description="Generate validated RF datasets."
    )

    parser.add_argument(
        "--output-dir",
        default="results/rf_datasets",
    )

    parser.add_argument(
        "--pilot",
        action="store_true",
    )

    args = parser.parse_args()

    run_experiment(
        args.output_dir,
        pilot=args.pilot,
    )


if __name__ == "__main__":
    main()

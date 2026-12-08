"""Scientific integrity validation for RF datasets."""

import numpy as np

from domains.rf.topologies import (
    REQUIRED_PARAMETERS,
    SUPPORTED_TOPOLOGIES,
)

from domains.rf.reference import (
    simulate_skrf_reference,
    compare_reference,
)

from domains.rf.validation import (
    validate_physical_response,
)

from .splitting import validate_split

from .representation import (
    encode_response,
    decode_response,
    representation_error,
)


def validate_dataset_structure(dataset):
    """Validate dataset dimensions, units and numerical values."""

    parameters = dataset.parameters
    frequency = dataset.frequency_hz
    responses = dataset.responses

    if parameters.ndim != 2:
        raise ValueError(
            "Parameters must be a two-dimensional matrix."
        )

    if parameters.shape[0] == 0:
        raise ValueError("Dataset cannot be empty.")

    if parameters.shape[1] != len(REQUIRED_PARAMETERS):
        raise ValueError("Incorrect parameter dimensions.")

    if tuple(dataset.parameter_names) != tuple(
        REQUIRED_PARAMETERS
    ):
        raise ValueError("Incorrect parameter ordering.")

    if parameters.dtype != np.float64:
        raise ValueError("Parameters must use float64.")

    if frequency.dtype != np.float64:
        raise ValueError("Frequency must use float64.")

    if responses.dtype != np.complex128:
        raise ValueError("Responses must use complex128.")

    if frequency.ndim != 1 or frequency.size < 2:
        raise ValueError("Invalid frequency dimensions.")

    if not np.all(np.diff(frequency) > 0):
        raise ValueError(
            "Frequency grid must be strictly increasing."
        )

    if np.any(frequency <= 0):
        raise ValueError("Frequencies must be positive.")

    if not dataset.topologies:
        raise ValueError("No circuit topologies found.")

    if len(set(dataset.topologies)) != len(
        dataset.topologies
    ):
        raise ValueError("Duplicate circuit topologies.")

    if not all(
        topology in SUPPORTED_TOPOLOGIES
        for topology in dataset.topologies
    ):
        raise ValueError("Unsupported circuit topology.")

    expected_shape = (
        dataset.design_count,
        dataset.topology_count,
        dataset.frequency_count,
        2,
        2,
    )

    if responses.shape != expected_shape:
        raise ValueError("Incorrect response tensor shape.")

    for name, array in (
        ("parameters", parameters),
        ("frequency", frequency),
        ("responses", responses),
    ):

        if not np.all(np.isfinite(array)):
            raise ValueError(
                f"Nonfinite values detected: {name}"
            )

    if np.any(parameters <= 0):
        raise ValueError(
            "Physical parameters must be positive."
        )

    z0 = dataset.reference_impedance_ohm

    if not np.isfinite(z0) or z0 <= 0:
        raise ValueError("Invalid reference impedance.")

    if dataset.metadata["domain"] != "rf":
        raise ValueError("Invalid dataset domain.")

    if dataset.metadata["frequency_unit"] != "Hz":
        raise ValueError("Incorrect frequency unit.")

    if dataset.metadata["response_unit"] != "dimensionless":
        raise ValueError("Incorrect response unit.")

    unique_count = np.unique(
        parameters,
        axis=0,
    ).shape[0]

    if unique_count != dataset.design_count:
        raise ValueError(
            "Duplicate parameter sets detected."
        )

    specifications = dataset.metadata[
        "parameter_specifications"
    ]

    if len(specifications) != parameters.shape[1]:
        raise ValueError(
            "Parameter metadata dimensions differ."
        )

    expected_units = ("ohm", "H", "F")

    for index, specification in enumerate(specifications):

        if specification["name"] != dataset.parameter_names[index]:
            raise ValueError(
                "Parameter metadata ordering differs."
            )

        if specification["unit"] != expected_units[index]:
            raise ValueError(
                "Incorrect physical parameter unit."
            )

        minimum = specification["minimum"]
        maximum = specification["maximum"]

        if not (
            np.isfinite(minimum)
            and np.isfinite(maximum)
            and 0 < minimum < maximum
        ):
            raise ValueError(
                "Invalid parameter bounds."
            )

        values = parameters[:, index]

        if np.any(values < minimum) or np.any(
            values > maximum
        ):
            raise ValueError(
                f"Parameter exceeds bounds: "
                f"{specification['name']}"
            )

    return {
        "is_valid": True,
        "design_count": dataset.design_count,
        "unique_design_count": int(unique_count),
        "duplicate_count": 0,
        "response_shape": list(responses.shape),
        "response_dtype": str(responses.dtype),
        "nonfinite_count": 0,
    }


def validate_dataset_splits(dataset):
    """Verify complete split coverage and group isolation."""

    if dataset.metadata.get("evaluation_only", False):

        if dataset.split is not None:
            raise ValueError(
                "Evaluation-only dataset contains training splits."
            )

        return {
            "is_valid": True,
            "evaluation_only": True,
            "overlap_count": 0,
        }

    if dataset.split is None:
        raise ValueError(
            "In-distribution dataset requires splits."
        )

    validate_split(
        dataset.split,
        dataset.design_count,
    )

    names = ("train", "validation", "test")

    groups = {
        name: getattr(dataset.split, name)
        for name in names
    }

    if any(values.size == 0 for values in groups.values()):
        raise ValueError("Dataset split cannot be empty.")

    response_indices = {
        name: dataset.response_indices(name)
        for name in names
    }

    for first_index, first in enumerate(names):

        for second in names[first_index + 1:]:

            if np.intersect1d(
                groups[first],
                groups[second],
            ).size:
                raise ValueError(
                    "Overlapping parameter sets."
                )

            if np.intersect1d(
                response_indices[first],
                response_indices[second],
            ).size:
                raise ValueError(
                    "Overlapping circuit responses."
                )

    combined = np.concatenate(
        list(response_indices.values())
    )

    if not np.array_equal(
        np.sort(combined),
        np.arange(dataset.response_count),
    ):
        raise ValueError(
            "Incomplete response split coverage."
        )

    design_indices = dataset.design_indices()

    for name in names:

        actual_groups = np.unique(
            design_indices[response_indices[name]]
        )

        if not np.array_equal(
            actual_groups,
            np.sort(groups[name]),
        ):
            raise ValueError(
                "Cross-topology group leakage detected."
            )

    return {
        "is_valid": True,
        "evaluation_only": False,
        "overlap_count": 0,
        "covered_design_count": dataset.design_count,
        "covered_response_count": dataset.response_count,
        "split_counts": {
            name: {
                "design_count": int(groups[name].size),
                "response_count": int(
                    response_indices[name].size
                ),
            }
            for name in names
        },
    }


def validate_dataset_physics(
    dataset,
    batch_size=64,
):
    """Validate every circuit response in bounded batches."""

    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or batch_size < 1
    ):
        raise ValueError("Invalid validation batch size.")

    responses = dataset.flattened_responses()

    tolerance = dataset.metadata[
        "physical_tolerance"
    ]

    maximum_singular_value = 0.0
    maximum_passivity_excess = 0.0
    maximum_reciprocity_error = 0.0
    maximum_outgoing_power = 0.0

    passivity_violations = 0
    reciprocity_violations = 0
    power_violations = 0

    for start in range(
        0,
        responses.shape[0],
        batch_size,
    ):

        batch = responses[
            start:start + batch_size
        ].reshape(-1, 2, 2)

        metrics = validate_physical_response(
            batch,
            tolerance=tolerance,
        )

        passivity = metrics["passivity"]
        reciprocity = metrics["reciprocity"]
        power = metrics["port_power"]

        maximum_singular_value = max(
            maximum_singular_value,
            passivity["maximum_singular_value"],
        )

        maximum_passivity_excess = max(
            maximum_passivity_excess,
            passivity["maximum_passivity_excess"],
        )

        maximum_reciprocity_error = max(
            maximum_reciprocity_error,
            reciprocity["maximum_reciprocity_error"],
        )

        maximum_outgoing_power = max(
            maximum_outgoing_power,
            power["maximum_outgoing_power"],
        )

        passivity_violations += passivity[
            "violation_count"
        ]

        reciprocity_violations += reciprocity[
            "violation_count"
        ]

        power_violations += power[
            "violation_count"
        ]

    passed = (
        passivity_violations == 0
        and reciprocity_violations == 0
        and power_violations == 0
    )

    return {
        "is_valid": passed,
        "tolerance": tolerance,
        "frequency_evaluations": (
            dataset.response_count
            * dataset.frequency_count
        ),
        "maximum_singular_value": maximum_singular_value,
        "maximum_passivity_excess": maximum_passivity_excess,
        "maximum_reciprocity_error": maximum_reciprocity_error,
        "maximum_outgoing_power": maximum_outgoing_power,
        "passivity_violations": passivity_violations,
        "reciprocity_violations": reciprocity_violations,
        "port_power_violations": power_violations,
    }


def validate_dataset_representation(
    dataset,
    batch_size=64,
):
    """Measure encoding error across the entire dataset."""

    if batch_size < 1:
        raise ValueError("Invalid batch size.")

    responses = dataset.flattened_responses()

    tolerances = {
        ("real_imag", "float32"): 1e-7,
        ("real_imag", "float64"): 1e-14,
        ("magnitude_phase", "float32"): 5e-7,
        ("magnitude_phase", "float64"): 1e-14,
    }

    records = []

    for representation in (
        "real_imag",
        "magnitude_phase",
    ):

        for dtype in (
            np.float32,
            np.float64,
        ):

            dtype_name = np.dtype(dtype).name

            maximum_error = 0.0
            total_absolute_error = 0.0
            total_squared_error = 0.0
            total_reference_squared = 0.0
            element_count = 0

            for start in range(
                0,
                responses.shape[0],
                batch_size,
            ):

                batch = responses[
                    start:start + batch_size
                ]

                encoded = encode_response(
                    batch,
                    representation,
                    dtype,
                )

                reconstructed = decode_response(
                    encoded,
                    representation,
                )

                error = np.abs(
                    batch - reconstructed
                )

                maximum_error = max(
                    maximum_error,
                    float(error.max()),
                )

                total_absolute_error += float(
                    error.sum()
                )

                total_squared_error += float(
                    np.sum(error ** 2)
                )

                total_reference_squared += float(
                    np.sum(np.abs(batch) ** 2)
                )

                element_count += error.size

            tolerance = tolerances[
                (representation, dtype_name)
            ]

            records.append(
                {
                    "representation": representation,
                    "dtype": dtype_name,
                    "element_count": element_count,
                    "maximum_absolute_error": maximum_error,
                    "mean_absolute_error": (
                        total_absolute_error
                        / element_count
                    ),
                    "rmse": float(
                        np.sqrt(
                            total_squared_error
                            / element_count
                        )
                    ),
                    "relative_l2_error": (
                        float(
                            np.sqrt(
                                total_squared_error
                                / total_reference_squared
                            )
                        )
                        if total_reference_squared > 0
                        else None
                    ),
                    "tolerance": tolerance,
                    "passed": bool(
                        maximum_error <= tolerance
                    ),
                }
            )

    return {
        "is_valid": all(
            record["passed"]
            for record in records
        ),
        "comparisons": records,
    }


def validate_dataset_reference(
    dataset,
    design_count=8,
    seed=2026,
    absolute_tolerance=1e-9,
    relative_tolerance=1e-8,
):
    """Cross-check sampled designs using scikit-rf."""

    if design_count < 1:
        raise ValueError("Invalid reference sample count.")

    count = min(
        design_count,
        dataset.design_count,
    )

    rng = np.random.default_rng(seed)

    selected = np.sort(
        rng.choice(
            dataset.design_count,
            size=count,
            replace=False,
        )
    )

    records = []

    for design_index in selected:

        parameters = dict(
            zip(
                dataset.parameter_names,
                dataset.parameters[
                    design_index
                ].tolist(),
            )
        )

        for topology_index, topology in enumerate(
            dataset.topologies
        ):

            candidate = dataset.responses[
                design_index,
                topology_index,
            ]

            reference = simulate_skrf_reference(
                topology,
                parameters,
                dataset.frequency_hz,
                dataset.reference_impedance_ohm,
            )

            metrics = compare_reference(
                candidate,
                reference,
            )

            passed = bool(
                np.allclose(
                    candidate,
                    reference,
                    atol=absolute_tolerance,
                    rtol=relative_tolerance,
                )
            )

            records.append(
                {
                    "design_index": int(design_index),
                    "topology": topology,
                    "parameters": parameters,
                    "comparison": metrics,
                    "passed": passed,
                }
            )

    return {
        "is_valid": all(
            record["passed"]
            for record in records
        ),
        "seed": seed,
        "selected_design_indices": selected.tolist(),
        "comparison_count": len(records),
        "passed_count": sum(
            record["passed"]
            for record in records
        ),
        "absolute_tolerance": absolute_tolerance,
        "relative_tolerance": relative_tolerance,
        "maximum_absolute_error": max(
            record["comparison"][
                "maximum_absolute_error"
            ]
            for record in records
        ),
        "records": records,
    }


def validate_rf_dataset(
    dataset,
    reference_design_count=8,
):
    """Execute the complete RF dataset validation protocol."""

    structure = validate_dataset_structure(dataset)
    splits = validate_dataset_splits(dataset)
    physics = validate_dataset_physics(dataset)

    representation = validate_dataset_representation(
        dataset
    )

    reference = validate_dataset_reference(
        dataset,
        design_count=reference_design_count,
    )

    sections = {
        "structure": structure,
        "splits": splits,
        "physics": physics,
        "representation": representation,
        "reference": reference,
    }

    return {
        "dataset_id": dataset.metadata["dataset_id"],
        **sections,
        "is_valid": all(
            section["is_valid"]
            for section in sections.values()
        ),
    }

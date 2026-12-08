"""Out-of-distribution RF dataset generation."""

from copy import deepcopy

import numpy as np

from .rf_dataset import generate_rf_dataset


def build_ood_configuration(
    base_config,
    ood_config,
    scenario_name,
    sample_count=None,
):
    """Create an isolated OOD dataset configuration."""

    scenarios = ood_config["scenarios"]

    if scenario_name not in scenarios:
        raise ValueError(
            f"Unknown OOD scenario: {scenario_name}"
        )

    scenario = scenarios[scenario_name]

    config = deepcopy(base_config)

    config["dataset_id"] = (
        f"{base_config['dataset_id']}_{scenario_name}"
    )

    config["seed"] = scenario["seed"]

    config["sampling"] = {
        "method": ood_config["sampling_method"],
        "sample_count": (
            sample_count
            if sample_count is not None
            else ood_config[
                "sample_count_per_scenario"
            ]
        ),
        "scramble": ood_config["scramble"],
    }

    overrides = scenario["parameter_overrides"]

    if not overrides:
        raise ValueError(
            "OOD scenario must override parameters."
        )

    for name, bounds in overrides.items():

        if name not in config["parameters"]:
            raise ValueError(
                f"Unknown parameter: {name}"
            )

        if set(bounds) != {"minimum", "maximum"}:
            raise ValueError(
                "OOD overrides must contain bounds only."
            )

        original = base_config["parameters"][name]

        minimum = bounds["minimum"]
        maximum = bounds["maximum"]

        if maximum <= minimum:
            raise ValueError(
                "Invalid OOD parameter bounds."
            )

        disjoint = (
            minimum > original["maximum"]
            or maximum < original["minimum"]
        )

        if not disjoint:
            raise ValueError(
                f"OOD bounds overlap training domain: {name}"
            )

        config["parameters"][name].update(
            bounds
        )

    return config


def validate_ood_separation(
    dataset,
    base_config,
    extrapolated_parameters,
):
    """Verify all OOD samples lie outside the ID domain."""

    extrapolated_parameters = set(
        extrapolated_parameters
    )

    if not extrapolated_parameters:
        raise ValueError(
            "At least one extrapolated parameter is required."
        )

    if not extrapolated_parameters.issubset(
        dataset.parameter_names
    ):
        raise ValueError(
            "Unknown extrapolated parameter."
        )

    outside_matrix = []

    for index, name in enumerate(
        dataset.parameter_names
    ):

        bounds = base_config["parameters"][name]

        values = dataset.parameters[:, index]

        outside = (
            (values < bounds["minimum"])
            | (values > bounds["maximum"])
        )

        outside_matrix.append(outside)

        if name in extrapolated_parameters:

            if not np.all(outside):
                raise ValueError(
                    f"OOD separation failed: {name}"
                )

        else:

            if np.any(outside):
                raise ValueError(
                    f"Unexpected extrapolation: {name}"
                )

    outside_matrix = np.column_stack(
        outside_matrix
    )

    outside_count = int(
        np.count_nonzero(
            np.any(
                outside_matrix,
                axis=1,
            )
        )
    )

    if outside_count != dataset.design_count:
        raise ValueError(
            "OOD dataset contains in-distribution designs."
        )

    if dataset.split is not None:
        raise ValueError(
            "OOD dataset must not contain training splits."
        )

    return {
        "design_count": dataset.design_count,
        "outside_id_count": outside_count,
        "outside_id_fraction": (
            outside_count
            / dataset.design_count
        ),
        "extrapolated_parameters": sorted(
            extrapolated_parameters
        ),
        "outside_count_per_parameter": {
            name: int(
                outside_matrix[:, index].sum()
            )
            for index, name in enumerate(
                dataset.parameter_names
            )
        },
        "is_separated": True,
    }


def generate_ood_dataset(
    base_config,
    ood_config,
    scenario_name,
    sample_count=None,
):
    """Generate a held-out extrapolation dataset."""

    configuration = build_ood_configuration(
        base_config,
        ood_config,
        scenario_name,
        sample_count,
    )

    dataset = generate_rf_dataset(
        configuration,
        create_split=False,
    )

    extrapolated_parameters = list(
        ood_config["scenarios"][
            scenario_name
        ]["parameter_overrides"]
    )

    separation = validate_ood_separation(
        dataset,
        base_config,
        extrapolated_parameters,
    )

    dataset.metadata.update(
        {
            "distribution": "out_of_distribution",
            "ood_scenario": scenario_name,
            "evaluation_only": True,
            "ood_separation": separation,
            "base_dataset_id": (
                base_config["dataset_id"]
            ),
        }
    )

    return dataset

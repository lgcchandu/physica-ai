"""Reproducible RF circuit dataset generation."""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from domains.rf.simulator import (
    RFCircuitDomain,
    logarithmic_frequency_grid,
)

from domains.rf.topologies import (
    REQUIRED_PARAMETERS,
    SUPPORTED_TOPOLOGIES,
)

from domains.rf.validation import (
    validate_physical_response,
)

from .sampling import (
    ParameterSpec,
    sample_parameters,
)

from .splitting import (
    DatasetSplit,
    create_dataset_split,
    validate_split,
    expand_group_indices,
)


@dataclass
class RFDataset:
    """Structured scientific RF dataset."""

    parameters: np.ndarray
    frequency_hz: np.ndarray
    responses: np.ndarray
    parameter_names: tuple
    topologies: tuple
    reference_impedance_ohm: float
    split: Optional[DatasetSplit]
    metadata: dict

    @property
    def design_count(self):

        return int(self.parameters.shape[0])

    @property
    def topology_count(self):

        return len(self.topologies)

    @property
    def frequency_count(self):

        return int(self.frequency_hz.size)

    @property
    def response_count(self):

        return (
            self.design_count
            * self.topology_count
        )

    @property
    def complex_element_count(self):

        return int(self.responses.size)

    def flattened_responses(self):
        """Return responses in design-major order."""

        return self.responses.reshape(
            self.response_count,
            self.frequency_count,
            2,
            2,
        )

    def flattened_parameters(self):
        """Repeat parameters for each topology."""

        return np.repeat(
            self.parameters,
            self.topology_count,
            axis=0,
        )

    def topology_indices(self):

        return np.tile(
            np.arange(
                self.topology_count,
                dtype=np.int64,
            ),
            self.design_count,
        )

    def design_indices(self):

        return np.repeat(
            np.arange(
                self.design_count,
                dtype=np.int64,
            ),
            self.topology_count,
        )

    def response_indices(self, split_name):

        if self.split is None:
            raise ValueError(
                "Dataset has no train/validation/test split."
            )

        if split_name not in (
            "train",
            "validation",
            "test",
        ):
            raise ValueError(
                f"Unknown split: {split_name}"
            )

        return expand_group_indices(
            getattr(self.split, split_name),
            self.topology_count,
        )


def parameter_specs_from_config(config):

    parameters = config["parameters"]

    if set(parameters) != set(REQUIRED_PARAMETERS):
        raise ValueError(
            "Configuration must define R, L and C."
        )

    specifications = []

    for name in REQUIRED_PARAMETERS:

        specification = parameters[name]

        specifications.append(
            ParameterSpec(
                name=name,
                minimum=specification["minimum"],
                maximum=specification["maximum"],
                scale=specification["scale"],
                unit=specification["unit"],
            )
        )

    return tuple(specifications)


def generate_rf_dataset(
    config,
    create_split=True,
):
    """Generate a deterministic RF dataset."""

    if config["domain"] != "rf":
        raise ValueError(
            "Expected an RF dataset configuration."
        )

    specifications = parameter_specs_from_config(
        config
    )

    sampling = config["sampling"]
    simulation = config["simulation"]
    validation = config["validation"]

    if simulation["response_dtype"] != "complex128":
        raise ValueError(
            "Raw responses must use complex128."
        )

    if simulation["frequency_spacing"] != "logarithmic":
        raise ValueError(
            "Unsupported frequency spacing."
        )

    parameters = sample_parameters(
        specifications=specifications,
        sample_count=sampling["sample_count"],
        method=sampling["method"],
        seed=config["seed"],
        scramble=sampling["scramble"],
    )

    if np.any(parameters <= 0):
        raise ValueError(
            "RF component parameters must be positive."
        )

    if np.unique(
        parameters,
        axis=0,
    ).shape[0] != parameters.shape[0]:
        raise ValueError(
            "Duplicate physical parameter sets detected."
        )

    topologies = tuple(
        simulation["topologies"]
    )

    if not topologies:
        raise ValueError(
            "At least one topology is required."
        )

    if len(set(topologies)) != len(topologies):
        raise ValueError(
            "Duplicate topologies are not allowed."
        )

    if not all(
        topology in SUPPORTED_TOPOLOGIES
        for topology in topologies
    ):
        raise ValueError(
            "Unsupported RF topology."
        )

    frequency = logarithmic_frequency_grid(
        minimum_hz=simulation["frequency_min_hz"],
        maximum_hz=simulation["frequency_max_hz"],
        points=simulation["frequency_points"],
    )

    reference_impedance = simulation[
        "reference_impedance_ohm"
    ]

    domains = [
        RFCircuitDomain(
            topology=topology,
            reference_impedance=reference_impedance,
        )
        for topology in topologies
    ]

    responses = np.empty(
        (
            parameters.shape[0],
            len(topologies),
            frequency.size,
            2,
            2,
        ),
        dtype=np.complex128,
    )

    parameter_names = tuple(
        specification.name
        for specification in specifications
    )

    for design_index, values in enumerate(parameters):

        physical_parameters = dict(
            zip(
                parameter_names,
                values.tolist(),
            )
        )

        for topology_index, domain in enumerate(domains):

            result = domain.simulate(
                physical_parameters,
                frequency,
            )

            responses[
                design_index,
                topology_index,
            ] = result.response

    split = None

    if create_split:

        splitting = config["splitting"]

        if splitting["strategy"] != "parameter_set":
            raise ValueError(
                "Only parameter-set splitting is supported."
            )

        split = create_dataset_split(
            sample_count=parameters.shape[0],
            train_fraction=splitting["train_fraction"],
            validation_fraction=splitting["validation_fraction"],
            test_fraction=splitting["test_fraction"],
            seed=splitting["seed"],
        )

        validate_split(
            split,
            parameters.shape[0],
        )

    metadata = {
        "schema_version": config["schema_version"],
        "dataset_id": config["dataset_id"],
        "domain": "rf",
        "measurement_type": "numerical_simulation",
        "sampling_method": sampling["method"],
        "sampling_seed": config["seed"],
        "parameter_specifications": [
            spec.snapshot()
            for spec in specifications
        ],
        "response_dtype": "complex128",
        "response_unit": "dimensionless",
        "frequency_unit": "Hz",
        "response_layout": [
            "design",
            "topology",
            "frequency",
            "output_port",
            "input_port",
        ],
        "s_parameter_order": [
            ["S11", "S12"],
            ["S21", "S22"],
        ],
        "physical_tolerance": validation[
            "physical_tolerance"
        ],
        "split_strategy": (
            "parameter_set"
            if create_split
            else "none"
        ),
    }

    return RFDataset(
        parameters=parameters,
        frequency_hz=frequency,
        responses=responses,
        parameter_names=parameter_names,
        topologies=topologies,
        reference_impedance_ohm=float(
            reference_impedance
        ),
        split=split,
        metadata=metadata,
    )


def summarize_dataset(dataset):
    """Return dataset dimensions and physical metrics."""

    responses = dataset.flattened_responses()

    physical = validate_physical_response(
        responses.reshape(-1, 2, 2),
        tolerance=dataset.metadata[
            "physical_tolerance"
        ],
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
        "response_storage_bytes": int(
            dataset.responses.nbytes
        ),
        "parameter_minimum": (
            dataset.parameters.min(axis=0).tolist()
        ),
        "parameter_maximum": (
            dataset.parameters.max(axis=0).tolist()
        ),
        "physical_validation": physical,
    }

    if dataset.split is not None:

        summary["splits"] = {
            name: {
                "design_count": int(
                    getattr(
                        dataset.split,
                        name,
                    ).size
                ),
                "response_count": int(
                    dataset.response_indices(
                        name
                    ).size
                ),
            }
            for name in (
                "train",
                "validation",
                "test",
            )
        }

    return summary

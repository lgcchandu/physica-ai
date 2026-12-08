"""Tests for the shared physical simulation interface."""

import numpy as np
import pytest

from domains.base import (
    PhysicalDomain,
    SimulationResult,
)


def make_result(**overrides):
    arguments = {
        "domain": "rf",
        "coordinates": np.array([1e6, 2e6]),
        "response": np.array([1 + 0j, 0.5 + 0.1j]),
        "parameters": {"resistance": 50.0},
        "coordinate_unit": "Hz",
        "response_unit": "dimensionless",
    }

    arguments.update(overrides)

    return SimulationResult(**arguments)


def test_valid_result():
    result = make_result()

    assert result.domain == "rf"
    assert result.sample_count == 2
    assert result.parameters["resistance"] == 50.0


def test_complex_response_preserved():
    result = make_result()

    assert np.iscomplexobj(result.response)


def test_multichannel_response():
    result = make_result(
        response=np.ones((2, 2, 2)),
    )

    assert result.response.shape == (2, 2, 2)


def test_read_only_arrays():
    result = make_result()

    with pytest.raises(ValueError):
        result.response[0] = 5.0

    with pytest.raises(ValueError):
        result.coordinates[0] = 0.0


def test_parameters_read_only():
    result = make_result()

    with pytest.raises(TypeError):
        result.parameters["resistance"] = 100.0


def test_defensive_copy():
    original = np.array([1.0, 2.0])

    result = make_result(response=original)

    original[0] = 99.0

    assert result.response[0] == 1.0


@pytest.mark.parametrize(
    "coordinates",
    [
        [],
        [1.0, 1.0],
        [2.0, 1.0],
        [1.0, np.nan],
        [1.0, np.inf],
        [[1.0, 2.0]],
    ],
)
def test_invalid_coordinates(coordinates):
    with pytest.raises(ValueError):
        make_result(coordinates=coordinates)


@pytest.mark.parametrize(
    "response",
    [
        [],
        [1.0],
        [1.0, np.nan],
        [1.0, np.inf],
        1.0,
    ],
)
def test_invalid_response(response):
    with pytest.raises(ValueError):
        make_result(response=response)


def test_invalid_domain_name():
    with pytest.raises(ValueError):
        make_result(domain="")


def test_invalid_units():
    with pytest.raises(ValueError):
        make_result(coordinate_unit="")


def test_invalid_parameters():
    with pytest.raises(ValueError):
        make_result(
            parameters={"resistance": np.inf},
        )


def test_boolean_parameters():
    with pytest.raises(TypeError):
        make_result(
            parameters={"resistance": True},
        )


def test_abstract_domain():
    with pytest.raises(TypeError):
        PhysicalDomain()


class ExampleDomain(PhysicalDomain):

    @property
    def name(self):
        return "example"

    def validate_parameters(self, parameters):
        if parameters["scale"] <= 0:
            raise ValueError("Scale must be positive.")

    def simulate(self, parameters, coordinates):
        self.validate_parameters(parameters)

        coordinates = np.asarray(coordinates)

        return SimulationResult(
            domain=self.name,
            coordinates=coordinates,
            response=coordinates * parameters["scale"],
            parameters=parameters,
            coordinate_unit="s",
            response_unit="dimensionless",
        )


def test_concrete_domain():
    domain = ExampleDomain()

    result = domain.simulate(
        {"scale": 2.0},
        np.array([1.0, 2.0, 3.0]),
    )

    np.testing.assert_allclose(
        result.response,
        [2.0, 4.0, 6.0],
    )

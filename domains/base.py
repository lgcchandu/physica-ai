"""Common interfaces for physical simulation domains."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

import numpy as np


@dataclass(frozen=True)
class SimulationResult:
    """Validated numerical output from a physical simulator."""

    domain: str
    coordinates: np.ndarray
    response: np.ndarray
    parameters: Mapping[str, float]
    coordinate_unit: str
    response_unit: str

    def __post_init__(self):
        if not isinstance(self.domain, str):
            raise TypeError("Domain must be a string.")

        if not self.domain.strip():
            raise ValueError("Domain name cannot be empty.")

        coordinates = np.array(
            self.coordinates,
            dtype=np.float64,
            copy=True,
        )

        response = np.array(
            self.response,
            copy=True,
        )

        if coordinates.ndim != 1:
            raise ValueError(
                "Coordinates must be one-dimensional."
            )

        if coordinates.size == 0:
            raise ValueError(
                "Coordinates cannot be empty."
            )

        if response.ndim == 0:
            raise ValueError(
                "Response must contain a coordinate axis."
            )

        if response.shape[0] != coordinates.size:
            raise ValueError(
                "Response and coordinate lengths must match."
            )

        if response.size == 0:
            raise ValueError(
                "Response cannot be empty."
            )

        if not np.issubdtype(
            response.dtype,
            np.number,
        ):
            raise TypeError(
                "Response must contain numerical values."
            )

        if not np.all(np.isfinite(coordinates)):
            raise ValueError(
                "Coordinates must contain finite values."
            )

        if not np.all(np.isfinite(response)):
            raise ValueError(
                "Response must contain finite values."
            )

        if np.any(np.diff(coordinates) <= 0):
            raise ValueError(
                "Coordinates must be strictly increasing."
            )

        parameters = {}

        for name, value in self.parameters.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError(
                    "Parameter names must be nonempty strings."
                )

            if isinstance(value, (bool, np.bool_)):
                raise TypeError(
                    "Physical parameters cannot be Boolean."
                )

            if not isinstance(
                value,
                (int, float, np.integer, np.floating),
            ):
                raise TypeError(
                    "Physical parameters must be real numbers."
                )

            if not np.isfinite(value):
                raise ValueError(
                    "Physical parameters must be finite."
                )

            parameters[name] = float(value)

        for unit in (
            self.coordinate_unit,
            self.response_unit,
        ):
            if not isinstance(unit, str) or not unit.strip():
                raise ValueError(
                    "Units must be nonempty strings."
                )

        coordinates.setflags(write=False)
        response.setflags(write=False)

        object.__setattr__(
            self,
            "coordinates",
            coordinates,
        )

        object.__setattr__(
            self,
            "response",
            response,
        )

        object.__setattr__(
            self,
            "parameters",
            MappingProxyType(parameters),
        )

    @property
    def sample_count(self) -> int:
        return int(self.coordinates.size)


class PhysicalDomain(ABC):
    """Abstract interface for physical simulation domains."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the physical domain identifier."""
        raise NotImplementedError

    @abstractmethod
    def validate_parameters(
        self,
        parameters: Mapping[str, float],
    ) -> None:
        """Validate domain-specific physical parameters."""
        raise NotImplementedError

    @abstractmethod
    def simulate(
        self,
        parameters: Mapping[str, float],
        coordinates: np.ndarray,
    ) -> SimulationResult:
        """Generate a numerical reference response."""
        raise NotImplementedError

"""Matched-budget sampling protocol for PhysicaAI P02."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Iterator

import numpy as np

from datasets.sampling import ParameterSpec

from evaluation.sampling_quality import (
    evaluate_sampling_quality,
)

from experiments.sampling_study import (
    SUPPORTED_METHODS,
    SamplingRun,
    evaluate_sampling_run,
    is_power_of_two,
    verify_sampling_reproducibility,
    verify_sobol_nested_prefix,
)


EXPERIMENT_ID = "P02"

DEFAULT_METHODS = (
    "uniform",
    "latin_hypercube",
    "sobol",
)

DEFAULT_BUDGETS = (
    64,
    128,
    256,
    512,
    1024,
    2048,
    4096,
)

DEFAULT_SEEDS = (
    42,
    43,
    44,
    45,
    46,
)


def validate_integer_sequence(
    name: str,
    values: tuple[int, ...],
    minimum: int,
) -> tuple[int, ...]:
    """Validate a nonempty sequence of unique integers."""

    if not values:
        raise ValueError(f"{name} cannot be empty")

    normalized = []

    for value in values:
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            or value < minimum
        ):
            raise ValueError(
                f"{name} must contain integers >= {minimum}"
            )

        normalized.append(int(value))

    if len(set(normalized)) != len(normalized):
        raise ValueError(
            f"{name} cannot contain duplicate values"
        )

    return tuple(normalized)


@dataclass(frozen=True)
class SamplingProtocol:
    """Controlled factorial sampling experiment."""

    methods: tuple[str, ...] = DEFAULT_METHODS
    budgets: tuple[int, ...] = DEFAULT_BUDGETS
    seeds: tuple[int, ...] = DEFAULT_SEEDS
    dimensions: int = 3
    scramble: bool = True

    def __post_init__(self) -> None:
        methods = tuple(self.methods)

        if not methods:
            raise ValueError("Methods cannot be empty")

        if any(
            method not in SUPPORTED_METHODS
            for method in methods
        ):
            raise ValueError(
                "Unsupported sampling method in protocol"
            )

        if len(set(methods)) != len(methods):
            raise ValueError(
                "Duplicate sampling methods"
            )

        budgets = validate_integer_sequence(
            "budgets",
            tuple(self.budgets),
            minimum=2,
        )

        seeds = validate_integer_sequence(
            "seeds",
            tuple(self.seeds),
            minimum=0,
        )

        if (
            isinstance(self.dimensions, (bool, np.bool_))
            or not isinstance(
                self.dimensions,
                (int, np.integer),
            )
            or self.dimensions < 1
        ):
            raise ValueError(
                "Dimensions must be a positive integer"
            )

        if not isinstance(self.scramble, bool):
            raise ValueError("Scramble must be boolean")

        if "sobol" in methods:
            if not all(
                is_power_of_two(budget)
                for budget in budgets
            ):
                raise ValueError(
                    "All matched budgets must be powers "
                    "of two when Sobol is included"
                )

        object.__setattr__(self, "methods", methods)

        object.__setattr__(
            self,
            "budgets",
            tuple(sorted(budgets)),
        )

        object.__setattr__(
            self,
            "seeds",
            tuple(sorted(seeds)),
        )

        object.__setattr__(
            self,
            "dimensions",
            int(self.dimensions),
        )

    @property
    def configuration_count(self) -> int:
        return (
            len(self.methods)
            * len(self.budgets)
            * len(self.seeds)
        )

    @property
    def total_sample_instances(self) -> int:
        return (
            len(self.methods)
            * len(self.seeds)
            * sum(self.budgets)
        )

    @property
    def sample_instances_per_method(self) -> int:
        return len(self.seeds) * sum(self.budgets)

    def snapshot(self) -> dict:
        """Return JSON-compatible experimental metadata."""

        return {
            "experiment_id": EXPERIMENT_ID,
            "methods": list(self.methods),
            "budgets": list(self.budgets),
            "seeds": list(self.seeds),
            "dimensions": self.dimensions,
            "scramble": self.scramble,
            "configuration_count": (
                self.configuration_count
            ),
            "total_sample_instances": (
                self.total_sample_instances
            ),
            "sample_instances_per_method": (
                self.sample_instances_per_method
            ),
        }


def build_sampling_runs(
    protocol: SamplingProtocol,
) -> tuple[SamplingRun, ...]:
    """Construct the complete factorial experiment."""

    runs = tuple(
        SamplingRun(
            method=method,
            sample_count=budget,
            dimensions=protocol.dimensions,
            seed=seed,
            scramble=protocol.scramble,
        )
        for method, budget, seed in product(
            protocol.methods,
            protocol.budgets,
            protocol.seeds,
        )
    )

    validate_matched_budgets(protocol, runs)

    return runs


def validate_matched_budgets(
    protocol: SamplingProtocol,
    runs: tuple[SamplingRun, ...],
) -> dict:
    """Verify complete and balanced experimental coverage."""

    expected = set(
        product(
            protocol.methods,
            protocol.budgets,
            protocol.seeds,
        )
    )

    observed = {
        (
            run.method,
            run.sample_count,
            run.seed,
        )
        for run in runs
    }

    if len(runs) != protocol.configuration_count:
        raise ValueError(
            "Incorrect experimental configuration count"
        )

    if len(observed) != len(runs):
        raise ValueError(
            "Duplicate experimental configurations"
        )

    if observed != expected:
        raise ValueError(
            "Incomplete factorial experiment"
        )

    run_ids = {run.run_id for run in runs}

    if len(run_ids) != len(runs):
        raise ValueError(
            "Duplicate experimental run identifiers"
        )

    for run in runs:
        if run.dimensions != protocol.dimensions:
            raise ValueError(
                "Inconsistent sampling dimensions"
            )

        if run.scramble != protocol.scramble:
            raise ValueError(
                "Inconsistent scrambling configuration"
            )

    counts_by_method = {
        method: sum(
            run.method == method
            for run in runs
        )
        for method in protocol.methods
    }

    samples_by_method = {
        method: sum(
            run.sample_count
            for run in runs
            if run.method == method
        )
        for method in protocol.methods
    }

    expected_runs_per_method = (
        len(protocol.budgets)
        * len(protocol.seeds)
    )

    if any(
        count != expected_runs_per_method
        for count in counts_by_method.values()
    ):
        raise ValueError(
            "Unequal configuration counts across methods"
        )

    if any(
        count != protocol.sample_instances_per_method
        for count in samples_by_method.values()
    ):
        raise ValueError(
            "Unequal sampling budgets across methods"
        )

    total_samples = sum(samples_by_method.values())

    if total_samples != protocol.total_sample_instances:
        raise ValueError(
            "Incorrect total sampling budget"
        )

    return {
        "configuration_count": len(runs),
        "unique_run_count": len(run_ids),
        "expected_configuration_count": (
            protocol.configuration_count
        ),
        "configurations_by_method": counts_by_method,
        "sample_instances_by_method": samples_by_method,
        "total_sample_instances": total_samples,
        "missing_configuration_count": 0,
        "duplicate_configuration_count": 0,
        "matched_budgets": True,
        "passed": True,
    }


def validate_parameter_specifications(
    specifications: list[ParameterSpec],
    dimensions: int,
) -> None:
    """Ensure all methods use identical physical coordinates."""

    if len(specifications) != dimensions:
        raise ValueError(
            "Parameter specification count does not "
            "match protocol dimensions"
        )

    if not all(
        isinstance(specification, ParameterSpec)
        for specification in specifications
    ):
        raise TypeError(
            "Expected ParameterSpec instances"
        )

    names = [
        specification.name
        for specification in specifications
    ]

    if len(set(names)) != len(names):
        raise ValueError(
            "Duplicate physical parameter names"
        )


def iter_sampling_results(
    protocol: SamplingProtocol,
    specifications: list[ParameterSpec] | None = None,
    verify_reproducibility: bool = True,
) -> Iterator[dict]:
    """Execute sampling configurations sequentially."""

    if not isinstance(verify_reproducibility, bool):
        raise ValueError(
            "verify_reproducibility must be boolean"
        )

    if specifications is not None:
        specifications = list(specifications)

        validate_parameter_specifications(
            specifications,
            protocol.dimensions,
        )

    runs = build_sampling_runs(protocol)

    for run in runs:
        result = evaluate_sampling_run(
            configuration=run,
            specifications=specifications,
        )

        result["sampling_quality"] = (
            evaluate_sampling_quality(
                result["unit_samples"]
            )
        )

        if verify_reproducibility:
            verification = (
                verify_sampling_reproducibility(run)
            )

            if not verification["passed"]:
                raise RuntimeError(
                    f"Reproducibility failed: {run.run_id}"
                )

            if (
                result["unit_samples_sha256"]
                != verification["first_sha256"]
            ):
                raise RuntimeError(
                    f"Evaluated sample fingerprint differs "
                    f"from repeated run: {run.run_id}"
                )

            result["reproducibility"] = verification

        yield result


def verify_protocol_sobol_prefixes(
    protocol: SamplingProtocol,
) -> list[dict]:
    """Verify consecutive configured dyadic Sobol budgets."""

    if "sobol" not in protocol.methods:
        return []

    available_budgets = set(protocol.budgets)

    records = []

    for seed in protocol.seeds:
        for budget in protocol.budgets:
            if budget * 2 not in available_budgets:
                continue

            run = SamplingRun(
                method="sobol",
                sample_count=budget,
                dimensions=protocol.dimensions,
                seed=seed,
                scramble=protocol.scramble,
            )

            record = verify_sobol_nested_prefix(run)

            if not record["passed"]:
                raise RuntimeError(
                    f"Sobol nested-prefix check failed: "
                    f"{run.run_id}"
                )

            records.append(record)

    return records


def create_pilot_protocol() -> SamplingProtocol:
    """Return a small protocol for integration validation."""

    return SamplingProtocol(
        methods=DEFAULT_METHODS,
        budgets=(64, 128),
        seeds=(42, 43),
        dimensions=3,
        scramble=True,
    )


def create_full_protocol() -> SamplingProtocol:
    """Return the complete P02 sampling protocol."""

    return SamplingProtocol(
        methods=DEFAULT_METHODS,
        budgets=DEFAULT_BUDGETS,
        seeds=DEFAULT_SEEDS,
        dimensions=3,
        scramble=True,
    )

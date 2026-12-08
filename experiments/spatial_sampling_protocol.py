"""Spatial evaluation integration for PhysicaAI P02."""

from __future__ import annotations

from typing import Iterator

import numpy as np

from datasets.sampling import ParameterSpec

from evaluation.spatial_metrics import (
    DEFAULT_PROBE_COUNT,
    DEFAULT_PROBE_SEED,
    PILOT_PROBE_COUNT,
    evaluate_spatial_quality,
    generate_coverage_probes,
)

from experiments.sampling_protocol import (
    SamplingProtocol,
    create_full_protocol,
    create_pilot_protocol,
    iter_sampling_results,
)

from experiments.sampling_study import (
    sampling_fingerprint,
)


def create_shared_probe_set(
    protocol: SamplingProtocol,
    probe_count: int = DEFAULT_PROBE_COUNT,
    probe_seed: int = DEFAULT_PROBE_SEED,
) -> dict:
    """Create one shared probe set for every sampling run."""

    if probe_seed in protocol.seeds:
        raise ValueError(
            "Coverage probe seed must differ from "
            "all experimental sampling seeds"
        )

    probes = generate_coverage_probes(
        dimensions=protocol.dimensions,
        probe_count=probe_count,
        seed=probe_seed,
    )

    repeated_probes = generate_coverage_probes(
        dimensions=protocol.dimensions,
        probe_count=probe_count,
        seed=probe_seed,
    )

    fingerprint = sampling_fingerprint(
        probes
    )

    repeated_fingerprint = sampling_fingerprint(
        repeated_probes
    )

    exact_match = bool(
        np.array_equal(
            probes,
            repeated_probes,
        )
    )

    if (
        not exact_match
        or fingerprint != repeated_fingerprint
    ):
        raise RuntimeError(
            "Coverage probe reproducibility failed"
        )

    probes.setflags(write=False)

    return {
        "coordinates": probes,
        "configuration": {
            "method": "sobol",
            "dimensions": protocol.dimensions,
            "probe_count": int(probe_count),
            "seed": int(probe_seed),
            "scramble": True,
            "coordinate_space": "unit_hypercube",
            "shared_across_configurations": True,
        },
        "sha256": fingerprint,
        "reproducibility": {
            "first_sha256": fingerprint,
            "second_sha256": repeated_fingerprint,
            "exact_array_match": exact_match,
            "fingerprint_match": (
                fingerprint == repeated_fingerprint
            ),
            "passed": True,
        },
    }


def iter_spatial_sampling_results(
    protocol: SamplingProtocol,
    specifications: list[ParameterSpec] | None = None,
    probe_count: int = DEFAULT_PROBE_COUNT,
    probe_seed: int = DEFAULT_PROBE_SEED,
    verify_reproducibility: bool = True,
) -> Iterator[dict]:
    """Execute matched sampling and spatial evaluations."""

    shared_probes = create_shared_probe_set(
        protocol=protocol,
        probe_count=probe_count,
        probe_seed=probe_seed,
    )

    probes = shared_probes["coordinates"]

    probe_fingerprint = shared_probes["sha256"]

    for result in iter_sampling_results(
        protocol=protocol,
        specifications=specifications,
        verify_reproducibility=verify_reproducibility,
    ):
        samples = result["unit_samples"]

        spatial_metrics = evaluate_spatial_quality(
            samples=samples,
            probes=probes,
        )

        if (
            sampling_fingerprint(probes)
            != probe_fingerprint
        ):
            raise RuntimeError(
                "Shared coverage probes were modified"
            )

        result["spatial_quality"] = spatial_metrics

        result["coverage_probe_configuration"] = dict(
            shared_probes["configuration"]
        )

        result["coverage_probe_sha256"] = (
            probe_fingerprint
        )

        result["coverage_probe_reproducibility"] = dict(
            shared_probes["reproducibility"]
        )

        result["coverage_probe_coordinates"] = probes

        yield result


def iter_pilot_spatial_results(
    specifications: list[ParameterSpec] | None = None,
) -> Iterator[dict]:
    """Execute the P02 pilot spatial sampling protocol."""

    protocol = create_pilot_protocol()

    yield from iter_spatial_sampling_results(
        protocol=protocol,
        specifications=specifications,
        probe_count=PILOT_PROBE_COUNT,
        probe_seed=DEFAULT_PROBE_SEED,
        verify_reproducibility=True,
    )


def iter_full_spatial_results(
    specifications: list[ParameterSpec] | None = None,
) -> Iterator[dict]:
    """Execute the complete P02 spatial sampling protocol."""

    protocol = create_full_protocol()

    yield from iter_spatial_sampling_results(
        protocol=protocol,
        specifications=specifications,
        probe_count=DEFAULT_PROBE_COUNT,
        probe_seed=DEFAULT_PROBE_SEED,
        verify_reproducibility=True,
    )

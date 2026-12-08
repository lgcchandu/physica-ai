"""P01: Numerical validation of the RF reference solver."""

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import skrf

from domains.rf.reference import (
    simulate_skrf_reference,
    compare_reference,
)

from domains.rf.simulator import (
    RFCircuitDomain,
    logarithmic_frequency_grid,
)

from domains.rf.topologies import (
    SUPPORTED_TOPOLOGIES,
)

from domains.rf.validation import (
    validate_physical_response,
)


EXPERIMENT_ID = "P01"

ABSOLUTE_TOLERANCE = 1e-9
RELATIVE_TOLERANCE = 1e-8
PHYSICAL_TOLERANCE = 1e-9


def write_json(path, data):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    temporary.write_text(
        json.dumps(
            data,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    temporary.replace(path)


def generate_designs(seed, count):

    rng = np.random.default_rng(seed)

    designs = []

    for index in range(count):

        designs.append(
            {
                "design_id": (
                    f"seed_{seed}_design_{index:03d}"
                ),
                "parameters": {
                    "resistance_ohm": float(
                        rng.uniform(1, 100)
                    ),
                    "inductance_h": float(
                        rng.uniform(10e-9, 500e-9)
                    ),
                    "capacitance_f": float(
                        rng.uniform(10e-12, 500e-12)
                    ),
                },
            }
        )

    return designs


def fingerprint(data):

    encoded = json.dumps(
        data,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")

    return hashlib.sha256(
        encoded
    ).hexdigest()


def run_validation(output_dir, pilot=False):

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    seeds = (
        [42]
        if pilot
        else [42, 43, 44, 45, 46]
    )

    designs_per_seed = (
        2 if pilot else 10
    )

    impedances = (
        [50.0]
        if pilot
        else [25.0, 50.0, 75.0]
    )

    frequency = logarithmic_frequency_grid(
        points=51 if pilot else 201
    )

    configuration = {
        "experiment_id": EXPERIMENT_ID,
        "mode": "pilot" if pilot else "full",
        "measurement_type": "numerical_simulation",
        "topologies": list(
            SUPPORTED_TOPOLOGIES
        ),
        "seeds": seeds,
        "designs_per_seed": designs_per_seed,
        "reference_impedances_ohm": impedances,
        "frequency_count": int(
            frequency.size
        ),
        "frequency_min_hz": float(
            frequency[0]
        ),
        "frequency_max_hz": float(
            frequency[-1]
        ),
        "parameter_ranges": {
            "resistance_ohm": [1, 100],
            "inductance_h": [10e-9, 500e-9],
            "capacitance_f": [10e-12, 500e-12],
        },
        "absolute_tolerance": (
            ABSOLUTE_TOLERANCE
        ),
        "relative_tolerance": (
            RELATIVE_TOLERANCE
        ),
        "physical_tolerance": (
            PHYSICAL_TOLERANCE
        ),
    }

    write_json(
        output_dir / "configuration.json",
        configuration,
    )

    environment = {
        "python": sys.version,
        "numpy": np.__version__,
        "scikit_rf": skrf.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
    }

    write_json(
        output_dir / "environment.json",
        environment,
    )

    designs = []

    for seed in seeds:

        for design in generate_designs(
            seed,
            designs_per_seed,
        ):

            designs.append(
                {
                    "seed": seed,
                    **design,
                }
            )

    write_json(
        output_dir / "designs.json",
        {
            "design_count": len(designs),
            "sha256": fingerprint(designs),
            "designs": designs,
        },
    )

    records = []
    candidates = []
    references = []
    response_ids = []

    for design in designs:

        for topology in SUPPORTED_TOPOLOGIES:

            for z0 in impedances:

                record = {
                    "experiment_id": EXPERIMENT_ID,
                    "design_id": design["design_id"],
                    "seed": design["seed"],
                    "topology": topology,
                    "reference_impedance_ohm": z0,
                    "parameters": design["parameters"],
                    "frequency_count": int(
                        frequency.size
                    ),
                }

                try:

                    domain = RFCircuitDomain(
                        topology,
                        z0,
                    )

                    candidate = domain.simulate(
                        design["parameters"],
                        frequency,
                    ).response

                    reference = simulate_skrf_reference(
                        topology,
                        design["parameters"],
                        frequency,
                        z0,
                    )

                    comparison = compare_reference(
                        candidate,
                        reference,
                    )

                    physical = (
                        validate_physical_response(
                            candidate,
                            PHYSICAL_TOLERANCE,
                        )
                    )

                    agreement = bool(
                        np.allclose(
                            candidate,
                            reference,
                            atol=ABSOLUTE_TOLERANCE,
                            rtol=RELATIVE_TOLERANCE,
                        )
                    )

                    response_id = len(candidates)

                    candidates.append(candidate)
                    references.append(reference)
                    response_ids.append(response_id)

                    record.update(
                        {
                            "status": "completed",
                            "response_index": response_id,
                            "comparison": comparison,
                            "physical_validation": physical,
                            "solver_agreement": agreement,
                            "passed": bool(
                                agreement
                                and physical[
                                    "is_physically_consistent"
                                ]
                            ),
                        }
                    )

                except Exception as error:

                    record.update(
                        {
                            "status": "failed",
                            "error": repr(error),
                            "passed": False,
                        }
                    )

                records.append(record)

    write_json(
        output_dir / "records.json",
        records,
    )

    response_shape = (
        0,
        frequency.size,
        2,
        2,
    )

    np.savez_compressed(
        output_dir / "responses.npz",
        frequency_hz=frequency,
        response_index=np.asarray(
            response_ids,
            dtype=np.int64,
        ),
        candidate=(
            np.stack(candidates)
            if candidates
            else np.empty(
                response_shape,
                dtype=np.complex128,
            )
        ),
        reference=(
            np.stack(references)
            if references
            else np.empty(
                response_shape,
                dtype=np.complex128,
            )
        ),
    )

    completed = [
        record
        for record in records
        if record["status"] == "completed"
    ]

    passed = [
        record
        for record in records
        if record["passed"]
    ]

    errors = [
        record["comparison"][
            "maximum_absolute_error"
        ]
        for record in completed
    ]

    summary = {
        "experiment_id": EXPERIMENT_ID,
        "mode": configuration["mode"],
        "measurement_type": (
            "numerical_simulation"
        ),
        "unique_design_count": len(designs),
        "total_comparisons": len(records),
        "completed_comparisons": len(completed),
        "passed_comparisons": len(passed),
        "failed_comparisons": (
            len(records) - len(passed)
        ),
        "frequency_evaluations": (
            len(completed) * frequency.size
        ),
        "complex_element_comparisons": (
            len(completed) * frequency.size * 4
        ),
        "maximum_absolute_error": (
            float(np.max(errors))
            if errors
            else None
        ),
        "median_maximum_absolute_error": (
            float(np.median(errors))
            if errors
            else None
        ),
        "maximum_passivity_excess": max(
            (
                record["physical_validation"][
                    "passivity"
                ]["maximum_passivity_excess"]
                for record in completed
            ),
            default=None,
        ),
        "maximum_reciprocity_error": max(
            (
                record["physical_validation"][
                    "reciprocity"
                ]["maximum_reciprocity_error"]
                for record in completed
            ),
            default=None,
        ),
        "design_sha256": fingerprint(designs),
    }

    write_json(
        output_dir / "summary.json",
        summary,
    )

    print(
        json.dumps(
            summary,
            indent=2,
        )
    )

    expected_count = (
        len(designs)
        * len(SUPPORTED_TOPOLOGIES)
        * len(impedances)
    )

    if len(records) != expected_count:
        raise RuntimeError(
            "Experimental matrix is incomplete."
        )

    if len(passed) != expected_count:
        raise RuntimeError(
            "Numerical validation failed. "
            "Inspect experimental artifacts."
        )

    return summary


def main():

    parser = argparse.ArgumentParser(
        description=(
            "PhysicaAI RF solver validation"
        )
    )

    parser.add_argument(
        "--output-dir",
        default="results/rf_validation",
    )

    parser.add_argument(
        "--pilot",
        action="store_true",
    )

    args = parser.parse_args()

    run_validation(
        args.output_dir,
        args.pilot,
    )


if __name__ == "__main__":
    main()

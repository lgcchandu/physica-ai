"""Training-only exploratory analysis for RF datasets."""

import numpy as np

from scipy.stats import (
    skew,
    kurtosis,
    spearmanr,
)

from domains.rf.fundamentals import (
    magnitude_to_db,
)


def training_design_indices(dataset):
    """Return training design indices only."""

    if dataset.metadata.get(
        "evaluation_only",
        False,
    ):
        raise ValueError(
            "Evaluation-only dataset is not allowed."
        )

    if dataset.split is None:
        raise ValueError(
            "Dataset requires training split."
        )

    indices = dataset.split.train

    if indices.size == 0:
        raise ValueError(
            "Training split cannot be empty."
        )

    return indices


def finite_or_none(value):

    value = float(value)

    return value if np.isfinite(value) else None


def numerical_statistics(values):
    """Calculate descriptive statistics."""

    values = np.asarray(
        values,
        dtype=np.float64,
    )

    if values.ndim != 1 or values.size == 0:
        raise ValueError(
            "Expected a nonempty numerical vector."
        )

    if not np.all(np.isfinite(values)):
        raise ValueError(
            "Statistics require finite values."
        )

    quantiles = np.percentile(
        values,
        [1, 25, 50, 75, 99],
    )

    standard_deviation = float(
        values.std()
    )

    nonconstant = (
        standard_deviation > 0
        and values.size >= 4
    )

    return {
        "count": int(values.size),
        "minimum": float(values.min()),
        "maximum": float(values.max()),
        "mean": float(values.mean()),
        "standard_deviation": standard_deviation,
        "percentile_01": float(quantiles[0]),
        "percentile_25": float(quantiles[1]),
        "median": float(quantiles[2]),
        "percentile_75": float(quantiles[3]),
        "percentile_99": float(quantiles[4]),
        "interquartile_range": float(
            quantiles[3] - quantiles[1]
        ),
        "skewness": (
            finite_or_none(
                skew(values, bias=False)
            )
            if nonconstant else None
        ),
        "excess_kurtosis": (
            finite_or_none(
                kurtosis(values, bias=False)
            )
            if nonconstant else None
        ),
    }


def matrix_to_json(matrix):

    matrix = np.asarray(matrix)

    return [
        [
            finite_or_none(value)
            for value in row
        ]
        for row in matrix
    ]


def analyze_training_parameters(dataset):
    """Analyze only the training physical designs."""

    indices = training_design_indices(
        dataset
    )

    parameters = dataset.parameters[
        indices
    ]

    statistics = {}

    for index, name in enumerate(
        dataset.parameter_names
    ):

        statistics[name] = numerical_statistics(
            parameters[:, index]
        )

    pearson = np.corrcoef(
        parameters,
        rowvar=False,
    )

    spearman = spearmanr(
        parameters,
        axis=0,
    ).statistic

    return {
        "analysis_scope": "training_only",
        "design_count": int(indices.size),
        "parameter_names": list(
            dataset.parameter_names
        ),
        "statistics": statistics,
        "pearson_correlation": matrix_to_json(
            pearson
        ),
        "spearman_correlation": matrix_to_json(
            spearman
        ),
    }


def analyze_training_responses(dataset):
    """Analyze training frequency responses by topology."""

    indices = training_design_indices(
        dataset
    )

    results = {}

    for topology_index, topology in enumerate(
        dataset.topologies
    ):

        responses = dataset.responses[
            indices,
            topology_index,
        ]

        transmission = responses[..., 1, 0]
        reflection = responses[..., 0, 0]

        transmission_db = magnitude_to_db(
            transmission
        )

        reflection_db = magnitude_to_db(
            reflection
        )

        peak_indices = np.argmax(
            np.abs(transmission),
            axis=1,
        )

        peak_frequencies = dataset.frequency_hz[
            peak_indices
        ]

        results[topology] = {
            "design_count": int(indices.size),
            "frequency_count": dataset.frequency_count,
            "transmission_db": numerical_statistics(
                transmission_db.ravel()
            ),
            "reflection_db": numerical_statistics(
                reflection_db.ravel()
            ),
            "peak_transmission_frequency_hz": (
                numerical_statistics(
                    peak_frequencies
                )
            ),
            "mean_transmission_db_by_frequency": (
                transmission_db.mean(
                    axis=0
                ).tolist()
            ),
            "median_transmission_db_by_frequency": (
                np.median(
                    transmission_db,
                    axis=0,
                ).tolist()
            ),
            "percentile_05_transmission_db": (
                np.percentile(
                    transmission_db,
                    5,
                    axis=0,
                ).tolist()
            ),
            "percentile_95_transmission_db": (
                np.percentile(
                    transmission_db,
                    95,
                    axis=0,
                ).tolist()
            ),
        }

    return {
        "analysis_scope": "training_only",
        "frequency_hz": (
            dataset.frequency_hz.tolist()
        ),
        "topologies": results,
    }


def analyze_training_dataset(dataset):
    """Execute the training-only exploratory analysis."""

    return {
        "dataset_id": dataset.metadata["dataset_id"],
        "analysis_scope": "training_only",
        "parameters": analyze_training_parameters(
            dataset
        ),
        "responses": analyze_training_responses(
            dataset
        ),
    }

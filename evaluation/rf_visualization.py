"""Publication-oriented RF dataset visualizations."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from datasets.analysis import (
    training_design_indices,
    analyze_training_parameters,
    analyze_training_responses,
)

from domains.rf.fundamentals import (
    magnitude_to_db,
)


COLORS = {
    "lowpass": "#2563eb",
    "highpass": "#0d9488",
    "bandpass": "#d97706",
}


def configure_plot_style():

    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "legend.fontsize": 9,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "axes.grid": True,
            "grid.alpha": 0.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def save_figure(figure, output_dir, name):

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    paths = []

    for extension in ("png", "pdf"):

        path = output_dir / (
            f"{name}.{extension}"
        )

        figure.savefig(
            path,
            bbox_inches="tight",
        )

        paths.append(str(path))

    plt.close(figure)

    return paths


def plot_parameter_distributions(
    dataset,
    output_dir,
):
    """Plot training parameter distributions."""

    indices = training_design_indices(
        dataset
    )

    parameters = dataset.parameters[
        indices
    ]

    labels = (
        "Resistance (ohm)",
        "Inductance (nH)",
        "Capacitance (pF)",
    )

    factors = (
        1.0,
        1e9,
        1e12,
    )

    figure, axes = plt.subplots(
        1,
        3,
        figsize=(12, 3.8),
    )

    for index, axis in enumerate(axes):

        axis.hist(
            parameters[:, index]
            * factors[index],
            bins=25,
            color="#2563eb",
            edgecolor="white",
            alpha=0.85,
        )

        axis.set_xlabel(
            labels[index]
        )

        axis.set_ylabel(
            "Training designs"
        )

    figure.suptitle(
        "Training Parameter Distributions"
    )

    figure.tight_layout()

    return save_figure(
        figure,
        output_dir,
        "rf_parameter_distributions",
    )


def plot_parameter_space(
    dataset,
    output_dir,
):
    """Plot pairwise training parameter coverage."""

    indices = training_design_indices(
        dataset
    )

    parameters = dataset.parameters[
        indices
    ].copy()

    parameters[:, 1] *= 1e9
    parameters[:, 2] *= 1e12

    labels = (
        "Resistance (ohm)",
        "Inductance (nH)",
        "Capacitance (pF)",
    )

    pairs = (
        (0, 1),
        (0, 2),
        (1, 2),
    )

    figure, axes = plt.subplots(
        1,
        3,
        figsize=(12, 4),
    )

    for axis, (first, second) in zip(
        axes,
        pairs,
    ):

        axis.scatter(
            parameters[:, first],
            parameters[:, second],
            s=7,
            alpha=0.35,
            color="#0d9488",
            rasterized=True,
        )

        axis.set_xlabel(
            labels[first]
        )

        axis.set_ylabel(
            labels[second]
        )

    figure.suptitle(
        "Training Parameter-Space Coverage"
    )

    figure.tight_layout()

    return save_figure(
        figure,
        output_dir,
        "rf_parameter_space",
    )


def plot_correlation_matrix(
    dataset,
    output_dir,
):
    """Plot training parameter correlations."""

    analysis = analyze_training_parameters(
        dataset
    )

    matrix = np.asarray(
        analysis["pearson_correlation"],
        dtype=np.float64,
    )

    figure, axis = plt.subplots(
        figsize=(5, 4.5)
    )

    image = axis.imshow(
        matrix,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
    )

    labels = ["R", "L", "C"]

    axis.set_xticks(
        np.arange(3),
        labels=labels,
    )

    axis.set_yticks(
        np.arange(3),
        labels=labels,
    )

    for row in range(3):

        for column in range(3):

            value = matrix[row, column]

            axis.text(
                column,
                row,
                f"{value:.3f}",
                ha="center",
                va="center",
                color=(
                    "white"
                    if abs(value) > 0.7
                    else "black"
                ),
            )

    axis.set_title(
        "Training Parameter Pearson Correlation"
    )

    figure.colorbar(
        image,
        ax=axis,
        label="Correlation",
    )

    figure.tight_layout()

    return save_figure(
        figure,
        output_dir,
        "rf_parameter_correlation",
    )


def plot_transmission_envelopes(
    dataset,
    output_dir,
):
    """Plot median and percentile transmission curves."""

    analysis = analyze_training_responses(
        dataset
    )

    frequency_mhz = (
        dataset.frequency_hz / 1e6
    )

    figure, axes = plt.subplots(
        1,
        len(dataset.topologies),
        figsize=(12, 4),
        squeeze=False,
    )

    for axis, topology in zip(
        axes[0],
        dataset.topologies,
    ):

        statistics = analysis[
            "topologies"
        ][topology]

        color = COLORS.get(
            topology,
            "#64748b",
        )

        axis.fill_between(
            frequency_mhz,
            statistics[
                "percentile_05_transmission_db"
            ],
            statistics[
                "percentile_95_transmission_db"
            ],
            color=color,
            alpha=0.18,
            label="5th-95th percentile",
        )

        axis.semilogx(
            frequency_mhz,
            statistics[
                "median_transmission_db_by_frequency"
            ],
            color=color,
            linewidth=2,
            label="Median",
        )

        axis.set_title(
            topology.capitalize()
        )

        axis.set_xlabel(
            "Frequency (MHz)"
        )

        axis.set_ylabel(
            "S21 magnitude (dB)"
        )

        axis.legend()

    figure.suptitle(
        "Training RF Transmission Envelopes"
    )

    figure.tight_layout()

    return save_figure(
        figure,
        output_dir,
        "rf_transmission_envelopes",
    )


def plot_example_responses(
    dataset,
    output_dir,
    seed=42,
    sample_count=5,
):
    """Plot reproducibly selected training responses."""

    indices = training_design_indices(
        dataset
    )

    rng = np.random.default_rng(seed)

    selected = np.sort(
        rng.choice(
            indices,
            size=min(
                sample_count,
                indices.size,
            ),
            replace=False,
        )
    )

    frequency_mhz = (
        dataset.frequency_hz / 1e6
    )

    figure, axes = plt.subplots(
        2,
        len(dataset.topologies),
        figsize=(12, 7),
        squeeze=False,
    )

    for topology_index, topology in enumerate(
        dataset.topologies
    ):

        for design_index in selected:

            response = dataset.responses[
                design_index,
                topology_index,
            ]

            axes[0, topology_index].semilogx(
                frequency_mhz,
                magnitude_to_db(
                    response[:, 1, 0]
                ),
                alpha=0.75,
                label=f"Design {design_index}",
            )

            axes[1, topology_index].semilogx(
                frequency_mhz,
                magnitude_to_db(
                    response[:, 0, 0]
                ),
                alpha=0.75,
            )

        axes[0, topology_index].set_title(
            topology.capitalize()
        )

        axes[0, topology_index].set_ylabel(
            "S21 magnitude (dB)"
        )

        axes[1, topology_index].set_ylabel(
            "S11 magnitude (dB)"
        )

        axes[1, topology_index].set_xlabel(
            "Frequency (MHz)"
        )

        axes[0, topology_index].legend(
            fontsize=7
        )

    figure.suptitle(
        "Representative Training RF Responses"
    )

    figure.tight_layout()

    paths = save_figure(
        figure,
        output_dir,
        "rf_example_responses",
    )

    return {
        "selected_design_indices": (
            selected.tolist()
        ),
        "seed": seed,
        "files": paths,
    }


def generate_eda_figures(
    dataset,
    output_dir,
):
    """Generate the complete RF EDA figure collection."""

    configure_plot_style()

    return {
        "parameter_distributions": (
            plot_parameter_distributions(
                dataset,
                output_dir,
            )
        ),
        "parameter_space": (
            plot_parameter_space(
                dataset,
                output_dir,
            )
        ),
        "parameter_correlation": (
            plot_correlation_matrix(
                dataset,
                output_dir,
            )
        ),
        "transmission_envelopes": (
            plot_transmission_envelopes(
                dataset,
                output_dir,
            )
        ),
        "example_responses": (
            plot_example_responses(
                dataset,
                output_dir,
            )
        ),
    }

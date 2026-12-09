"""Generate reproducible research figures from P02 statistics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


METHOD_LABELS = {
    "uniform": "Uniform",
    "latin_hypercube": "Latin hypercube",
    "sobol": "Sobol",
}

TOPOLOGY_LABELS = {
    "lowpass": "Low-pass",
    "highpass": "High-pass",
    "bandpass": "Band-pass",
}

PARAMETER_LABELS = {
    "resistance_ohm": "Resistance",
    "inductance_h": "Inductance",
    "capacitance_f": "Capacitance",
}

COLORS = (
    "#0072B2",
    "#D55E00",
    "#009E73",
)

MARKERS = ("o", "s", "^")


def configure_style():
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "legend.fontsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "axes.grid": True,
            "grid.alpha": 0.2,
        }
    )


def save_figure(figure, output_dir, filename):
    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    paths = []

    for extension in ("png", "pdf"):
        path = output_dir / (
            f"{filename}.{extension}"
        )

        figure.savefig(
            path,
            bbox_inches="tight",
            dpi=300,
        )

        paths.append(str(path))

    plt.close(figure)

    return paths


def metric_summary(record, metric_path):
    summary = record["metrics"][metric_path]

    statistics = summary["statistics"]

    if statistics is None:
        return np.nan, np.nan, []

    mean = statistics["mean"]

    standard_deviation = statistics[
        "standard_deviation"
    ]

    seed_values = [
        item["value"]
        for item in summary["seed_records"]
        if item["value"] is not None
    ]

    return (
        mean,
        (
            standard_deviation
            if standard_deviation is not None
            else np.nan
        ),
        seed_values,
    )


def plot_metric_series(
    axis,
    records,
    x_field,
    metric_path,
    label,
    color,
    marker,
):
    records = sorted(
        records,
        key=lambda item: item[x_field],
    )

    x_values = []
    means = []
    deviations = []

    for record in records:
        x = record[x_field]

        mean, deviation, seeds = metric_summary(
            record,
            metric_path,
        )

        x_values.append(x)
        means.append(mean)
        deviations.append(deviation)

        if seeds:
            axis.scatter(
                [x] * len(seeds),
                seeds,
                color=color,
                alpha=0.35,
                s=13,
                zorder=2,
            )

    axis.plot(
        x_values,
        means,
        color=color,
        marker=marker,
        linewidth=1.6,
        markersize=5,
        label=label,
        zorder=3,
    )

    for x, mean, deviation in zip(
        x_values,
        means,
        deviations,
    ):
        if np.isfinite(mean) and np.isfinite(deviation):
            axis.errorbar(
                x,
                mean,
                yerr=deviation,
                color=color,
                capsize=3,
                linewidth=0.9,
                fmt="none",
                alpha=0.8,
            )


def set_safe_y_scale(axis, records, metric_path):
    """Use log scale only when observations and error bars are positive."""

    values = []

    for record in records:
        mean, deviation, seeds = metric_summary(
            record,
            metric_path,
        )

        values.extend(seeds)

        if np.isfinite(mean):
            values.append(mean)

            if np.isfinite(deviation):
                values.append(mean - deviation)

    if values and all(
        np.isfinite(value) and value > 0.0
        for value in values
    ):
        axis.set_yscale("log")


def plot_sampling_metric(
    report,
    output_dir,
    metric_path,
    ylabel,
    title,
    filename,
):
    records = report["sampling"]["summaries"]

    figure, axis = plt.subplots(
        figsize=(7.2, 4.5)
    )

    methods = report["sampling"]["methods"]

    for index, method in enumerate(methods):
        group = [
            record
            for record in records
            if record["method"] == method
        ]

        plot_metric_series(
            axis=axis,
            records=group,
            x_field="sample_count",
            metric_path=metric_path,
            label=METHOD_LABELS.get(method, method),
            color=COLORS[index % len(COLORS)],
            marker=MARKERS[index % len(MARKERS)],
        )

    axis.set_xscale("log", base=2)

    set_safe_y_scale(
        axis,
        records,
        metric_path,
    )

    budgets = report["sampling"]["sample_budgets"]

    axis.set_xticks(budgets)
    axis.set_xticklabels(
        [str(value) for value in budgets]
    )

    axis.set_xlabel("Sample budget")
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    axis.legend()

    figure.text(
        0.5,
        0.01,
        "Seed-level means and sample standard deviations; "
        "faint points show individual seeds.",
        ha="center",
        fontsize=8,
    )

    figure.tight_layout(
        rect=(0, 0.05, 1, 1)
    )

    return save_figure(
        figure,
        output_dir,
        filename,
    )


def plot_frequency_convergence(report, output_dir):
    records = report[
        "frequency_convergence"
    ]["summaries"]

    metric_path = "metrics.relative_l2_error"

    figure, axis = plt.subplots(
        figsize=(7.2, 4.5)
    )

    topologies = report[
        "frequency_convergence"
    ]["topologies"]

    for index, topology in enumerate(topologies):
        group = [
            record
            for record in records
            if record["topology"] == topology
        ]

        plot_metric_series(
            axis=axis,
            records=group,
            x_field="frequency_points",
            metric_path=metric_path,
            label=TOPOLOGY_LABELS.get(
                topology, topology
            ),
            color=COLORS[index % len(COLORS)],
            marker=MARKERS[index % len(MARKERS)],
        )

    axis.set_xscale("log")

    set_safe_y_scale(
        axis,
        records,
        metric_path,
    )

    budgets = report[
        "frequency_convergence"
    ]["frequency_budgets"]

    axis.set_xticks(budgets)
    axis.set_xticklabels(
        [str(value) for value in budgets]
    )

    axis.set_xlabel("Frequency points")
    axis.set_ylabel("Complex relative L2 error")

    axis.set_title(
        "RF frequency-grid convergence"
    )

    axis.legend()

    figure.text(
        0.5,
        0.01,
        "Dense numerical reference; seed-level mean ± SD.",
        ha="center",
        fontsize=8,
    )

    figure.tight_layout(
        rect=(0, 0.05, 1, 1)
    )

    return save_figure(
        figure,
        output_dir,
        "p02_f04_frequency_convergence",
    )


def plot_derivative_convergence(report, output_dir):
    study = report["parameter_sensitivity"]

    records = study["summaries"]

    topologies = study["topologies"]

    parameters = study["parameters"]

    metric_path = (
        "metrics.derivative_relative_l2_error"
    )

    figure, axes = plt.subplots(
        1,
        len(topologies),
        figsize=(4.2 * len(topologies), 4.4),
        squeeze=False,
    )

    for axis, topology in zip(
        axes[0],
        topologies,
    ):
        topology_records = [
            record
            for record in records
            if record["topology"] == topology
        ]

        for index, parameter in enumerate(parameters):
            group = [
                record
                for record in topology_records
                if record["parameter_name"] == parameter
            ]

            plot_metric_series(
                axis=axis,
                records=group,
                x_field="step_size",
                metric_path=metric_path,
                label=PARAMETER_LABELS.get(
                    parameter, parameter
                ),
                color=COLORS[index % len(COLORS)],
                marker=MARKERS[index % len(MARKERS)],
            )

        axis.set_xscale("log")
        axis.invert_xaxis()

        set_safe_y_scale(
            axis,
            topology_records,
            metric_path,
        )

        axis.set_title(
            TOPOLOGY_LABELS.get(topology, topology)
        )

        axis.set_xlabel("Logarithmic perturbation step")

    axes[0, 0].set_ylabel(
        "Derivative relative L2 error"
    )

    axes[0, -1].legend()

    figure.suptitle(
        "Finite-difference derivative convergence"
    )

    figure.text(
        0.5,
        0.01,
        "Small-step numerical reference; "
        "seed-level mean ± SD.",
        ha="center",
        fontsize=8,
    )

    figure.tight_layout(
        rect=(0, 0.05, 1, 0.94)
    )

    return save_figure(
        figure,
        output_dir,
        "p02_f05_derivative_convergence",
    )


def plot_physical_sensitivity(report, output_dir):
    study = report["parameter_sensitivity"]

    finest_step = min(study["step_sizes"])

    records = [
        record
        for record in study["summaries"]
        if record["step_size"] == finest_step
    ]

    topologies = study["topologies"]

    parameters = study["parameters"]

    metric_path = (
        "metrics.root_mean_squared_sensitivity"
    )

    figure, axis = plt.subplots(
        figsize=(8, 4.8)
    )

    positions = np.arange(len(topologies))

    width = 0.8 / len(parameters)

    for index, parameter in enumerate(parameters):
        means = []
        deviations = []

        offset = (
            index - (len(parameters) - 1) / 2
        ) * width

        for topology in topologies:
            group = [
                record
                for record in records
                if (
                    record["topology"] == topology
                    and record["parameter_name"] == parameter
                )
            ]

            if len(group) != 1:
                raise ValueError(
                    "Missing or duplicate sensitivity summary"
                )

            mean, deviation, seeds = metric_summary(
                group[0],
                metric_path,
            )

            means.append(mean)
            deviations.append(deviation)

        axis.bar(
            positions + offset,
            means,
            width=width,
            color=COLORS[index % len(COLORS)],
            label=PARAMETER_LABELS.get(
                parameter, parameter
            ),
            alpha=0.85,
        )

        for x, mean, deviation in zip(
            positions + offset,
            means,
            deviations,
        ):
            if np.isfinite(mean) and np.isfinite(deviation):
                axis.errorbar(
                    x,
                    mean,
                    yerr=deviation,
                    fmt="none",
                    color="black",
                    capsize=3,
                )

    axis.set_xticks(positions)

    axis.set_xticklabels(
        [
            TOPOLOGY_LABELS.get(name, name)
            for name in topologies
        ]
    )

    axis.set_ylabel("RMS logarithmic sensitivity")

    axis.set_title(
        f"Physical parameter sensitivity (h={finest_step:g})"
    )

    axis.legend()

    figure.text(
        0.5,
        0.01,
        "Finest candidate step; seed-level mean ± SD. "
        "Local sensitivity, not global importance.",
        ha="center",
        fontsize=8,
    )

    figure.tight_layout(
        rect=(0, 0.05, 1, 1)
    )

    return save_figure(
        figure,
        output_dir,
        "p02_f06_physical_sensitivity",
    )


def generate_p02_figures(report, output_dir):
    if report["experiment_id"] != "P02":
        raise ValueError(
            "Expected a P02 statistical report"
        )

    configure_style()

    paths = []

    sampling_figures = [
        (
            "metrics.centered_discrepancy",
            "Centered discrepancy",
            "Sampling discrepancy comparison",
            "p02_f01_sampling_discrepancy",
        ),
        (
            "spatial_quality.probe_coverage.mean_probe_distance",
            "Mean probe distance",
            "Sampling coverage comparison",
            "p02_f02_probe_coverage",
        ),
        (
            "spatial_quality.nearest_neighbor.mean_nearest_neighbor_distance",
            "Mean nearest-neighbor distance",
            "Sampling nearest-neighbor comparison",
            "p02_f03_nearest_neighbor",
        ),
    ]

    for path, ylabel, title, filename in sampling_figures:
        paths.extend(
            plot_sampling_metric(
                report,
                output_dir,
                path,
                ylabel,
                title,
                filename,
            )
        )

    paths.extend(
        plot_frequency_convergence(
            report,
            output_dir,
        )
    )

    paths.extend(
        plot_derivative_convergence(
            report,
            output_dir,
        )
    )

    paths.extend(
        plot_physical_sensitivity(
            report,
            output_dir,
        )
    )

    manifest = {
        "experiment_id": "P02",
        "figure_count": len(paths) // 2,
        "file_count": len(paths),
        "formats": ["png", "pdf"],
        "png_dpi": 300,
        "files": paths,
    }

    manifest_path = (
        Path(output_dir) / "figure_manifest.json"
    )

    manifest_path.write_text(
        json.dumps(
            manifest,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    return manifest


def main():
    parser = argparse.ArgumentParser(
        description="Generate PhysicaAI P02 research figures"
    )

    parser.add_argument(
        "--input",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    report = json.loads(
        args.input.read_text(
            encoding="utf-8"
        )
    )

    manifest = generate_p02_figures(
        report,
        args.output_dir,
    )

    print(
        json.dumps(manifest, indent=2)
    )


if __name__ == "__main__":
    main()

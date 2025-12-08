from typing import Dict, List
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


def plot_hist_set_sizes(
    sizes_by_method: Dict[str, np.ndarray],
    bins: int = 20,
    title: str = "Histogram of prediction set sizes",
):
    """
    sizes_by_method: dict like {"Naive": np.array([...]), "APS": ..., "RAPS": ...}
    """
    plt.figure(figsize=(7, 5))
    for name, sizes in sizes_by_method.items():
        plt.hist(
            sizes,
            bins=bins,
            density=True,
            histtype="step",
            label=name,
        )
    plt.xlabel("Set size")
    plt.ylabel("Density")
    plt.title(title)
    plt.legend()
    plt.tight_layout()


def barplot_coverage_size(
    df: pd.DataFrame,
    title: str = "Coverage and Set Size",
    methods_order: List[str] = None,
):
    """
    df: DataFrame with columns ['Predictor', 'Coverage', 'Size'] at minimum.
    """
    if methods_order is None:
        methods_order = ["Fixed", "Naive", "APS", "RAPS"]

    df_plot = df.set_index("Predictor").loc[methods_order]
    x = np.arange(len(methods_order))

    width = 0.35
    fig, ax1 = plt.subplots(figsize=(7, 5))

    # coverage on left y-axis
    ax1.bar(
        x - width / 2,
        df_plot["Coverage"],
        width,
        label="Coverage",
    )
    ax1.set_ylabel("Coverage")
    ax1.set_ylim(0, 1.05)
    ax1.set_xticks(x)
    ax1.set_xticklabels(methods_order, rotation=0)
    ax1.set_xlabel("Predictor")

    # set size on right y-axis
    ax2 = ax1.twinx()
    ax2.bar(
        x + width / 2,
        df_plot["Size"],
        width,
        label="Size",
    )
    ax2.set_ylabel("Average set size")

    plt.title(title)
    fig.tight_layout()


def barplot_adaptiveness(df_bins: pd.DataFrame, title: str = "Adaptiveness by bin"):
    """
    df_bins columns expected:
    ['bin_label', 'method', 'coverage', 'avg_size', 'n_points']
    """
    methods = df_bins["method"].unique()
    bins = df_bins["bin_label"].unique()

    bins_sorted = sorted(bins, key=lambda s: int(s.split("-")[0]))
    x = np.arange(len(bins_sorted))
    width = 0.8 / len(methods)

    fig, ax = plt.subplots(figsize=(8, 5))

    for m_i, m in enumerate(methods):
        df_m = df_bins[df_bins["method"] == m].set_index("bin_label").loc[bins_sorted]
        ax.bar(
            x + m_i * width,
            df_m["avg_size"],
            width,
            label=m,
        )

    ax.set_xticks(x + width * (len(methods) - 1) / 2)
    ax.set_xticklabels(bins_sorted, rotation=45)
    ax.set_ylabel("Average set size")
    ax.set_xlabel("True-label rank bin")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()

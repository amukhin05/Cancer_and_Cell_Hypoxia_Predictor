"""Save figures and tables for the analysis by notebook section."""

from datetime import datetime
from pathlib import Path

import matplotlib

# Select a file-only backend before pyplot or seaborn can create Tk windows.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.metrics import ConfusionMatrixDisplay

from .config import DATASET_ORDER, DATASET_TITLES, RESULTS_ROOT


def save_figure(name, fig):
    """Save a section-relative PNG and release its memory before the next plot."""
    path = RESULTS_ROOT / "figures" / f"{name}.png"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200, bbox_inches="tight")
    finally:
        plt.close(fig)


def save_csv(table, path):
    """Keep a locked CSV intact and report the alternate path to the caller."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        table.to_csv(path, index=False)
    except PermissionError:
        if not path.is_file():
            raise
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        alternate = path.with_name(f"{path.stem}_{stamp}{path.suffix}")
        table.to_csv(alternate, index=False, mode="x")
        print(f"Could not overwrite {path}. Saved a new copy at {alternate}")
        return alternate
    return path


def save_table(name, table):
    """Write a CSV with the same columns and row order as the analysis table."""
    return save_csv(table, RESULTS_ROOT / "tables" / f"{name}.csv")


def configure_plots():
    print(f"Saving figures and tables under {RESULTS_ROOT}")
    sns.set_theme(color_codes=True)
    plt.rcParams["figure.dpi"] = 100


def plot_quality_control(qc_df):
    # Plot the main QC metrics before and after filtering.

    def plot_qc_violin(ax, metric, title, log_y=False):
        sns.violinplot(
            data=qc_df,
            x="cell_line",
            y=metric,
            hue="status",
            split=True,
            inner="quart",
            cut=0,
            ax=ax,
            order=["HCC1806", "MCF7"],
            hue_order=["unfiltered", "filtered"],
        )

        if log_y:
            ax.set_yscale("log")

        ax.set_title(title)
        ax.set_xlabel("")

        ax.legend(title="", loc="best", fontsize=9)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    plot_qc_violin(
        axes[0, 0],
        metric="library_size",
        title="Library size (total counts)",
        log_y=True,
    )

    plot_qc_violin(
        axes[0, 1],
        metric="genes_detected",
        title="Genes detected per cell",
    )

    plot_qc_violin(
        axes[1, 0],
        metric="frac_zeros",
        title="Fraction of zero entries per cell",
    )

    plot_qc_violin(
        axes[1, 1],
        metric="mito_fraction",
        title="Mitochondrial fraction per cell",
    )

    fig.suptitle("SmartSeq QC: unfiltered vs filtered", y=1.00, fontsize=13)
    fig.tight_layout()

    save_figure("04_quality_control/filtering_comparison", fig)


def plot_cell_distributions(sample):
    fig = plt.figure(figsize=(12, 4))
    sns.violinplot(data=np.log2(sample + 1), cut=0)
    plt.xticks(rotation=90)
    plt.title("MCF7 SmartSeq: log2(x+1) per-cell distribution (10 sampled cells)")
    save_figure("05_exploration/log2_expression_sample", fig)


def plot_sparsity(sparsity_df):
    fig = plt.figure(figsize=(8, 4))
    sns.barplot(data=sparsity_df, x="dataset", y="percent_zero")
    plt.ylabel("% zero values")
    plt.title("Sparsity by dataset")
    plt.tight_layout()
    save_figure("05_exploration/sparsity_by_dataset", fig)


CONDITION_COLORS = {
    "Normoxia": "#2f6f9f",
    "Hypoxia": "#c44e52",
}


def sample_for_plot(df, max_points=8000):
    assert isinstance(df, pd.DataFrame), "plot input must be a DataFrame"
    assert isinstance(max_points, int) and max_points > 0, "max_points must be a positive integer"
    if len(df) <= max_points:
        return df
    return df.sample(max_points, random_state=42)


def plot_pca_variance(pca_variance, component_grids, variance_thresholds):
    # Raw scree plot across all fitted components.
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=False, sharey=True)
    for ax, dataset_name in zip(axes.ravel(), DATASET_ORDER):
        variance = pca_variance[dataset_name]
        ax.plot(variance["component"], variance["explained_variance_ratio"], linewidth=1)
        for k in component_grids[dataset_name]:
            ax.axvline(k, color="grey", alpha=0.15, linewidth=0.8)
        ax.set_title(DATASET_TITLES[dataset_name])
        ax.set_xlabel("Principal component")
        ax.set_ylabel("Explained variance ratio")
        ax.grid(alpha=0.25)
    plt.tight_layout()
    save_figure("06_dimensionality/pca_scree", fig)

    # Cumulative variance over all fitted components.
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=False, sharey=True)
    for ax, dataset_name in zip(axes.ravel(), DATASET_ORDER):
        variance = pca_variance[dataset_name]
        ax.plot(variance["component"], variance["cumulative_variance"], linewidth=1.2)
        for threshold in variance_thresholds:
            ax.axhline(threshold, color="grey", linestyle="--", linewidth=1)
        ax.set_title(DATASET_TITLES[dataset_name])
        ax.set_xlabel("Principal component")
        ax.set_ylabel("Cumulative variance")
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.25)
    plt.tight_layout()
    save_figure("06_dimensionality/pca_cumulative_variance", fig)

    # Threshold-focused cumulative plot: show components until 90% is reached, or all fitted components if not reached.
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=False, sharey=True)
    for ax, dataset_name in zip(axes.ravel(), DATASET_ORDER):
        variance = pca_variance[dataset_name]
        reached_90 = variance.loc[variance["cumulative_variance"] >= 0.90, "component"]
        x_max = int(reached_90.iloc[0] * 1.10) if len(reached_90) else int(variance["component"].max())
        x_max = min(x_max, int(variance["component"].max()))
        plot_df = variance.query("component <= @x_max")
        ax.plot(plot_df["component"], plot_df["cumulative_variance"], linewidth=1.2)
        for threshold in variance_thresholds:
            ax.axhline(threshold, color="grey", linestyle="--", linewidth=1)
        ax.set_title(DATASET_TITLES[dataset_name])
        ax.set_xlabel("Principal component")
        ax.set_ylabel("Cumulative variance")
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.25)
    plt.tight_layout()
    save_figure("06_dimensionality/pca_cumulative_variance_90pct", fig)

    # Log-scale scree plot for the long tail of explained variance.
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=False, sharey=True)
    for ax, dataset_name in zip(axes.ravel(), DATASET_ORDER):
        variance = pca_variance[dataset_name]
        ax.plot(variance["component"], variance["explained_variance_ratio"], linewidth=1)
        ax.set_yscale("log")
        ax.set_title(f"{DATASET_TITLES[dataset_name]} log scree")
        ax.set_xlabel("Principal component")
        ax.set_ylabel("Explained variance ratio, log scale")
        ax.grid(alpha=0.25, which="both")
    plt.tight_layout()
    save_figure("06_dimensionality/pca_log_scree", fig)


def plot_pca_coordinates(pca_2d_coords, pca_3d_coords, pca_variance):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, dataset_name in zip(axes.ravel(), DATASET_ORDER):
        plot_df = sample_for_plot(pca_2d_coords[dataset_name])
        for condition, group in plot_df.groupby("condition"):
            ax.scatter(
                group["PC1"],
                group["PC2"],
                s=8,
                alpha=0.55,
                label=condition,
                color=CONDITION_COLORS.get(condition),
                edgecolors="none",
            )
        var = pca_variance[dataset_name]["explained_variance_ratio"]
        ax.set_title(DATASET_TITLES[dataset_name])
        ax.set_xlabel(f"PC1 ({var.iloc[0] * 100:.1f}%)")
        ax.set_ylabel(f"PC2 ({var.iloc[1] * 100:.1f}%)")
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, fontsize=8)

    plt.tight_layout()
    save_figure("06_dimensionality/pca_2d_by_condition", fig)

    for dataset_name in DATASET_ORDER:
        plot_df = sample_for_plot(pca_3d_coords[dataset_name])
        var = pca_variance[dataset_name]["explained_variance_ratio"]

        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection="3d")
        for condition, group in plot_df.groupby("condition"):
            ax.scatter(
                group["PC1"],
                group["PC2"],
                group["PC3"],
                s=8,
                alpha=0.5,
                label=condition,
                color=CONDITION_COLORS.get(condition),
                edgecolors="none",
            )
        ax.set_title(f"{DATASET_TITLES[dataset_name]} PCA, first three PCs")
        ax.set_xlabel(f"PC1 ({var.iloc[0] * 100:.1f}%)")
        ax.set_ylabel(f"PC2 ({var.iloc[1] * 100:.1f}%)")
        ax.set_zlabel(f"PC3 ({var.iloc[2] * 100:.1f}%)")
        ax.legend(frameon=False, fontsize=8)
        plt.tight_layout()
        save_figure(f"06_dimensionality/pca_3d_{dataset_name}", fig)


def plot_umap(umap, umap_embeddings, umap_input_components, default_umap_params):
    if umap is not None and umap_embeddings:
        fig, axes = plt.subplots(2, 2, figsize=(12, 9))
        for ax, dataset_name in zip(axes.ravel(), DATASET_ORDER):
            key = (dataset_name, default_umap_params["n_neighbors"], default_umap_params["min_dist"])
            if key not in umap_embeddings:
                ax.set_title(f"{DATASET_TITLES[dataset_name]} UMAP unavailable")
                ax.axis("off")
                continue

            plot_df = sample_for_plot(umap_embeddings[key])
            for condition, group in plot_df.groupby("condition"):
                ax.scatter(
                    group["UMAP1"],
                    group["UMAP2"],
                    s=8,
                    alpha=0.55,
                    label=condition,
                    color=CONDITION_COLORS.get(condition),
                    edgecolors="none",
                )
            ax.set_title(f"{DATASET_TITLES[dataset_name]} UMAP on {umap_input_components[dataset_name]} PCs")
            ax.set_xlabel("UMAP1")
            ax.set_ylabel("UMAP2")
            ax.grid(alpha=0.2)
            ax.legend(frameon=False, fontsize=8)

        plt.tight_layout()
        save_figure("06_dimensionality/umap_by_condition", fig)
    elif umap is None:
        print("UMAP plot skipped because umap-learn is not installed.")
    else:
        print("UMAP plot skipped because no embeddings were stored.")


def make_2x2_dataset_axes(figsize=(12, 9), sharex=False, sharey=False):
    assert len(DATASET_ORDER) == 4, "2x2 dataset plot requires exactly four datasets"
    assert (
        len(figsize) == 2 and figsize[0] > 0 and figsize[1] > 0
    ), "figsize must contain positive width and height"
    fig, axes = plt.subplots(2, 2, figsize=figsize, sharex=sharex, sharey=sharey)
    return fig, dict(zip(DATASET_ORDER, axes.ravel()))


def finish_2x2_figure(title=None, *, name="dataset_overview"):
    assert title is None or isinstance(title, str), "title must be None or a string"
    if title is not None:
        plt.suptitle(title, y=1.02)
    plt.tight_layout()
    save_figure(name, plt.gcf())


def plot_dr_feature_availability(available_feature_sets):
    if available_feature_sets.empty:
        print("No stored DR feature sets available to plot.")
        return

    plot_df = available_feature_sets.pivot_table(
        index="method",
        columns="dataset",
        values="n_feature_sets",
        fill_value=0,
        aggfunc="sum",
    ).reindex(columns=DATASET_ORDER)

    ax = plot_df.plot(kind="bar", figsize=(12, 5), width=0.8)
    ax.set_title("Stored DR feature-set counts by method and dataset")
    ax.set_xlabel("DR method")
    ax.set_ylabel("Number of stored component settings")
    ax.legend(title="Dataset", frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    save_figure("08_evaluation/feature_set_counts", ax.figure)


def plot_best_available_dr_visuals(umap_embeddings, pca_2d_coords):
    use_umap = len(umap_embeddings) > 0
    default_umap_params = {"n_neighbors": 15, "min_dist": 0.01}

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, dataset_name in zip(axes.ravel(), DATASET_ORDER):
        if (
            use_umap
            and (dataset_name, default_umap_params["n_neighbors"], default_umap_params["min_dist"])
            in umap_embeddings
        ):
            view_name = "UMAP on PCA"
            df = umap_embeddings[
                (dataset_name, default_umap_params["n_neighbors"], default_umap_params["min_dist"])
            ]
            x_col, y_col = "UMAP1", "UMAP2"
        else:
            view_name = "PCA PC1/PC2"
            df = pca_2d_coords[dataset_name]
            x_col, y_col = "PC1", "PC2"

        plot_df = sample_for_plot(df)
        for condition, group in plot_df.groupby("condition"):
            ax.scatter(
                group[x_col],
                group[y_col],
                s=8,
                alpha=0.55,
                label=condition,
                color=CONDITION_COLORS.get(condition),
                edgecolors="none",
            )
        ax.set_title(f"{DATASET_TITLES[dataset_name]}: {view_name}")
        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, fontsize=8)

    plt.tight_layout()
    save_figure("08_evaluation/best_embeddings", fig)


def plot_cluster_grid(
    pca_2d_coords, cluster_assignments, method, setting, color_by="cluster", title_suffix=""
):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, dataset_name in zip(axes.ravel(), DATASET_ORDER):
        key = (dataset_name, method, str(setting))
        if key not in cluster_assignments:
            ax.set_title(f"{DATASET_TITLES[dataset_name]} unavailable")
            ax.axis("off")
            continue

        plot_df = pca_2d_coords[dataset_name][["PC1", "PC2"]].join(cluster_assignments[key])
        plot_df = sample_for_plot(plot_df)
        for value, group in plot_df.groupby(color_by):
            ax.scatter(group["PC1"], group["PC2"], s=8, alpha=0.55, label=str(value), edgecolors="none")
        ax.set_title(f"{DATASET_TITLES[dataset_name]} {title_suffix}".strip())
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, fontsize=7)

    plt.tight_layout()
    save_figure(f"10_clustering/{method}_{setting}_by_{color_by}", fig)


def plot_best_setting_grid(
    pca_2d_coords, cluster_assignments, method, best_settings, color_by="cluster", title_suffix=""
):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, dataset_name in zip(axes.ravel(), DATASET_ORDER):
        setting = best_settings.get(dataset_name)
        key = (dataset_name, method, str(setting))
        if setting is None or key not in cluster_assignments:
            ax.set_title(f"{DATASET_TITLES[dataset_name]} unavailable")
            ax.axis("off")
            continue

        plot_df = pca_2d_coords[dataset_name][["PC1", "PC2"]].join(cluster_assignments[key])
        plot_df = sample_for_plot(plot_df)
        for value, group in plot_df.groupby(color_by):
            ax.scatter(group["PC1"], group["PC2"], s=8, alpha=0.55, label=str(value), edgecolors="none")
        ax.set_title(f"{DATASET_TITLES[dataset_name]} {title_suffix} {setting}".strip())
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, fontsize=7)

    plt.tight_layout()
    save_figure(f"10_clustering/{method}_best_by_{color_by}", fig)


def plot_cluster_dendrograms(cluster_inputs, max_cells, random_state):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, dataset_name in zip(axes.ravel(), DATASET_ORDER):
        X = cluster_inputs[dataset_name]
        sample_n = min(max_cells, len(X))
        sample_index = X.sample(sample_n, random_state=random_state).index if len(X) > sample_n else X.index
        Z = linkage(X.loc[sample_index].to_numpy(dtype=np.float32), method="ward")
        dendrogram(Z, ax=ax, no_labels=True, color_threshold=None)
        ax.set_title(f"{DATASET_TITLES[dataset_name]} sampled dendrogram")
        ax.set_xlabel("Sampled cells")
        ax.set_ylabel("Ward distance")
    plt.tight_layout()
    save_figure("10_clustering/dendrograms", fig)


def plot_cluster_metrics(best_cluster_rows):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.barplot(data=best_cluster_rows, x="dataset", y="silhouette", hue="method", ax=axes[0])
    axes[0].set_title("Best silhouette by method and dataset")
    axes[0].set_xlabel("Dataset")
    axes[0].set_ylabel("Silhouette")
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].legend(frameon=False)

    sns.barplot(data=best_cluster_rows, x="dataset", y="nmi_condition", hue="method", ax=axes[1])
    axes[1].set_title("Post-hoc condition agreement")
    axes[1].set_xlabel("Dataset")
    axes[1].set_ylabel("NMI with condition")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].legend(frameon=False)

    plt.tight_layout()
    save_figure("10_clustering/best_metrics_by_method", fig)


def plot_best_clusters(pca_2d_coords, cluster_assignments, best_cluster_lookup):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, dataset_name in zip(axes.ravel(), DATASET_ORDER):
        method, setting = best_cluster_lookup[dataset_name]
        plot_df = pca_2d_coords[dataset_name][["PC1", "PC2"]].join(
            cluster_assignments[(dataset_name, method, str(setting))]
        )
        plot_df = sample_for_plot(plot_df)
        for cluster_id, group in plot_df.groupby("cluster"):
            ax.scatter(group["PC1"], group["PC2"], s=8, alpha=0.55, label=str(cluster_id), edgecolors="none")
        ax.set_title(f"{DATASET_TITLES[dataset_name]}: {method}, {setting}")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.grid(alpha=0.2)
        ax.legend(title="Cluster", frameon=False, fontsize=7)
    plt.tight_layout()
    save_figure("10_clustering/best_clusters", fig)


def plot_model_comparison(valid_results):
    plot_df = valid_results.copy()
    plot_df["model_short"] = plot_df["model"]

    for dataset_name in DATASET_ORDER:
        sub = plot_df.query("dataset == @dataset_name").sort_values("mean_roc_auc", ascending=True)

        fig = plt.figure(figsize=(9, max(4, 0.35 * len(sub))))
        plt.barh(sub["model_short"], sub["mean_roc_auc"], xerr=sub["std_roc_auc"])
        plt.xlim(0.0, 1.0)
        plt.xlabel("Cross-validated ROC-AUC")
        plt.ylabel("Model")
        plt.title(f"{DATASET_TITLES.get(dataset_name, dataset_name)}: supervised model comparison")
        plt.grid(axis="x", alpha=0.25)
        plt.tight_layout()
        save_figure(f"11_classification/model_comparison_{dataset_name}", fig)


def plot_confusion_matrices(confusion_matrices, best_model_lookup):
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    axes = axes.ravel()

    for ax, dataset_name in zip(axes, DATASET_ORDER):
        cm = confusion_matrices[dataset_name]
        model_name = best_model_lookup[dataset_name]
        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=["Normoxia", "Hypoxia"],
        )
        disp.plot(ax=ax, values_format="d", colorbar=False)
        ax.set_title(f"{DATASET_TITLES.get(dataset_name, dataset_name)}\n{model_name}")

    plt.tight_layout()
    save_figure("11_classification/confusion_matrices", fig)


def plot_shared_genes(transfer_df, metric, label, pearson_r, spearman_r):
    fig = plt.figure(figsize=(6, 5))

    sns.regplot(data=transfer_df, x="shared_genes", y=metric)

    plt.xlabel("Shared Genes")
    plt.ylabel(label)
    plt.title(f"{label} vs Shared Genes\n" f"Pearson r={pearson_r:.3f}, Spearman ρ={spearman_r:.3f}")

    plt.tight_layout()
    save_figure(f"12_transfer/shared_genes_vs_{metric}", fig)


def plot_transfer_heatmaps(transfer_df):
    metrics_to_plot = {"roc_auc": "ROC-AUC", "accuracy": "Accuracy", "f1": "F1 Score"}

    for metric, title in metrics_to_plot.items():
        metric_matrix = transfer_df.pivot(index="train_dataset", columns="test_dataset", values=metric)

        fig = plt.figure(figsize=(7, 6))

        sns.heatmap(metric_matrix, annot=True, fmt=".3f", cmap="viridis", vmin=0.50, vmax=1.00)

        plt.title(f"Cross-Dataset Generalization ({title})", fontsize=14)
        plt.xlabel("Test Dataset")
        plt.ylabel("Train Dataset")

        plt.tight_layout()
        save_figure(f"12_transfer/heatmap_{metric}", fig)


def plot_transfer_by_category(transfer_df):
    metrics = {"roc_auc": "ROC-AUC", "f1": "F1 Score", "accuracy": "Accuracy"}

    for metric, label in metrics.items():
        fig = plt.figure(figsize=(8, 5))

        sns.boxplot(data=transfer_df, x="category", y=metric)

        sns.stripplot(data=transfer_df, x="category", y=metric, color="black", alpha=0.6)

        plt.ylabel(label)
        plt.xlabel("")
        plt.title(f"Impact of Dataset Shift on Hypoxia Classification ({label})")
        plt.xticks(rotation=20)

        plt.tight_layout()
        save_figure(f"12_transfer/by_category_{metric}", fig)


def plot_multi_vs_single(multi_vs_single_df):
    metric_configs = [
        (
            "multi_dataset_accuracy",
            "best_single_accuracy",
            "accuracy",
            "Accuracy",
            "Does Multi-Dataset Training Improve Accuracy?",
        ),
        (
            "multi_dataset_f1",
            "best_single_f1",
            "f1",
            "F1 Score",
            "Does Multi-Dataset Training Improve F1 Score?",
        ),
        (
            "multi_dataset_auc",
            "best_single_auc",
            "roc_auc",
            "ROC-AUC",
            "Does Multi-Dataset Training Improve ROC-AUC?",
        ),
    ]

    for multi_col, single_col, value_name, ylabel, title in metric_configs:
        plot_df = multi_vs_single_df.melt(
            id_vars="held_out_dataset",
            value_vars=[multi_col, single_col],
            var_name="training_strategy",
            value_name=value_name,
        )

        plot_df["training_strategy"] = plot_df["training_strategy"].replace(
            {multi_col: "Multi-dataset training", single_col: "Best single-dataset training"}
        )

        fig = plt.figure(figsize=(9, 5))

        sns.barplot(data=plot_df, x="held_out_dataset", y=value_name, hue="training_strategy")

        plt.axhline(0.5, linestyle="--")

        plt.ylabel(ylabel)
        plt.xlabel("Held-Out Dataset")
        plt.title(title)

        plt.xticks(rotation=20)
        plt.tight_layout()
        save_figure(f"14_multi_dataset/multi_vs_single_{value_name}", fig)


def plot_transfer_networks(transfer_df):
    network_metrics = {"accuracy": "Accuracy", "f1": "F1 Score", "roc_auc": "ROC-AUC"}

    for metric, label in network_metrics.items():
        G = nx.DiGraph()

        for _, row in transfer_df.iterrows():
            if row["train_dataset"] == row["test_dataset"]:
                continue

            G.add_edge(row["train_dataset"], row["test_dataset"], weight=row[metric])

        fig = plt.figure(figsize=(9, 9))

        pos = nx.spring_layout(G, seed=42)

        nx.draw(G, pos, with_labels=True, node_size=3500)

        edge_labels = {(u, v): f"{d['weight']:.2f}" for u, v, d in G.edges(data=True)}

        nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels)

        plt.title(f"Cross-Dataset Transfer Network ({label})")
        save_figure(f"14_multi_dataset/transfer_network_{metric}", fig)


def plot_gene_similarity(similarity_matrix):
    fig = plt.figure(figsize=(7, 6))

    sns.heatmap(similarity_matrix, annot=True, cmap="mako")

    plt.title("Gene Set Stability (Jaccard Similarity)")

    plt.tight_layout()
    save_figure("13_feature_stability/gene_set_similarity", fig)


def plot_gene_frequency(gene_frequency_df):
    fig = plt.figure(figsize=(10, 8))

    plot_df = gene_frequency_df.head(25)

    sns.barplot(data=plot_df, x="frequency", y="gene")

    plt.xlabel("Datasets Selected In")
    plt.ylabel("Gene")
    plt.title("Most Consistently Selected Hypoxia Genes")

    plt.tight_layout()
    save_figure("13_feature_stability/top_gene_frequency", fig)


def plot_generalization_gaps(gap_df):
    gap_metrics = {
        "accuracy_gap": "Accuracy Generalization Gap",
        "f1_gap": "F1 Generalization Gap",
        "roc_auc_gap": "ROC-AUC Generalization Gap",
    }

    for metric, title in gap_metrics.items():
        fig = plt.figure(figsize=(8, 5))

        sns.barplot(data=gap_df, x="held_out_dataset", y=metric)

        plt.axhline(0, linestyle="--")

        plt.ylabel("Generalization Gap")
        plt.xlabel("Held-Out Dataset")
        plt.title(title)

        plt.xticks(rotation=20)
        plt.tight_layout()
        save_figure(f"13_feature_stability/{metric}", fig)

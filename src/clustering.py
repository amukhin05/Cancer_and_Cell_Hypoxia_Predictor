"""Section 10. Compare clustering methods on reduced and full expression matrices."""

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans, MiniBatchKMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.neighbors import NearestNeighbors

from . import visualization as viz
from .config import DATASET_ORDER
from .dimensionality import standardize_matrix_for_pca


CLUSTERING_RANDOM_STATE = 42
CLUSTERING_COMPONENT_TARGET = 64
CLUSTERING_K_GRID = [2, 3, 4, 5, 6]
CLUSTERING_MAX_SCORE_CELLS = 3000
CLUSTERING_MAX_DENDROGRAM_CELLS = 300
CLUSTERING_MAX_HIERARCHICAL_CELLS = 6000
CLUSTERING_HIERARCHICAL_RUNTIME_BUDGET_SECONDS = 120
CLUSTERING_DBSCAN_RUNTIME_BUDGET_SECONDS = 90
CLUSTERING_KMEANS_FULL_RUNTIME_BUDGET_SECONDS = 180
CLUSTERING_KNN_RUNTIME_BUDGET_SECONDS = 120
FULL_KMEANS_BATCH_SIZE = 1024
KNN_NEIGHBORS_GRID = [50, 75]
KNN_DISTANCE_QUANTILES = [0.25, 0.40]
KNN_MIN_CLUSTER_SIZE = 20
DBSCAN_EPS_GRID = [0.8, 1.2, 1.6]
DBSCAN_MIN_SAMPLES = 10


def select_clustering_features(dr, dataset_name, target_components=CLUSTERING_COMPONENT_TARGET):
    assert dataset_name in DATASET_ORDER, f"Unknown dataset: {dataset_name}"
    assert dataset_name in dr.dr_meta, f"Missing metadata for {dataset_name}"
    assert int(target_components) > 0, "target component count must be positive"

    available_pca_keys = [
        key
        for key in dr.dr_feature_sets
        if key[0] == dataset_name and key[1] == "PCA" and key[2] <= target_components
    ]

    if available_pca_keys:
        chosen_key = max(available_pca_keys, key=lambda key: key[2])
        features = dr.dr_feature_sets[chosen_key].copy()
        source_name = f"dr_feature_sets[{chosen_key}]"
    else:
        n_components = min(target_components, dr.pca_scores[dataset_name].shape[1])
        features = dr.pca_scores[dataset_name].iloc[:, :n_components].copy()
        source_name = f"pca_scores first {n_components} PCs"

    assert features.index.equals(
        dr.dr_meta[dataset_name].index
    ), f"Metadata mismatch for {dataset_name} clustering input"
    assert np.isfinite(
        features.to_numpy(dtype=np.float32, copy=False)
    ).all(), f"Non-finite clustering input for {dataset_name}"
    return features, source_name


def make_full_clustering_features(dr, dataset_name):
    assert dataset_name in dr.dr_tables, f"Missing DR-ready table for {dataset_name}"
    X_scaled, _ = standardize_matrix_for_pca(dr.dr_tables[dataset_name])
    features = pd.DataFrame(
        X_scaled,
        index=dr.dr_tables[dataset_name].index,
        columns=dr.dr_tables[dataset_name].columns,
    )
    assert features.index.equals(
        dr.dr_meta[dataset_name].index
    ), f"Full-data metadata mismatch for {dataset_name}"
    assert features.shape[1] == 3000, f"Expected 3000 full-data features for {dataset_name}"
    return features, "standardized full 3000-gene matrix"


def safe_silhouette(features, labels, max_cells=CLUSTERING_MAX_SCORE_CELLS):
    labels = pd.Series(labels, index=features.index)
    labels = labels.loc[labels != -1]
    X = features.loc[labels.index]

    if len(labels) < 3 or labels.nunique() < 2 or labels.nunique() >= len(labels):
        return np.nan
    if labels.value_counts().min() < 2:
        return np.nan

    if len(labels) > max_cells:
        per_cluster = max(2, max_cells // labels.nunique())
        sampled_parts = []
        for _, cluster_index in labels.groupby(labels).groups.items():
            cluster_index = pd.Index(cluster_index)
            n_take = min(len(cluster_index), per_cluster)
            sampled_parts.extend(
                cluster_index.to_series().sample(n_take, random_state=CLUSTERING_RANDOM_STATE).index.tolist()
            )

        sampled_index = pd.Index(sampled_parts).unique()
        if len(sampled_index) > max_cells:
            sampled_index = (
                sampled_index.to_series().sample(max_cells, random_state=CLUSTERING_RANDOM_STATE).index
            )
        labels = labels.loc[sampled_index]
        X = X.loc[sampled_index]

    if len(labels) < 3 or labels.nunique() < 2 or labels.nunique() >= len(labels):
        return np.nan
    if labels.value_counts().min() < 2:
        return np.nan

    try:
        return float(silhouette_score(X.to_numpy(dtype=np.float32), labels.to_numpy()))
    except ValueError:
        return np.nan


def interpret_cluster_summary(summary, purity_threshold=0.75):
    if summary.empty:
        return "no usable clusters"
    if summary["dominant_fraction"].min() >= purity_threshold:
        return "clear label-skewed clusters"
    if summary["dominant_fraction"].mean() >= 0.65:
        return "partial label structure"
    return "mixed clusters"


@dataclass
class ClusteringResults:
    """Assignments, fitted models and comparisons for a single analysis run."""

    dr_meta: dict
    assignments: dict = field(default_factory=dict)
    models: dict = field(default_factory=dict)
    metric_rows: list = field(default_factory=list)
    summary_rows: list = field(default_factory=list)

    def record_cluster_result(self, dataset_name, method, setting, labels, features):
        labels = pd.Series(labels, index=features.index, name="cluster")
        assert labels.index.equals(
            self.dr_meta[dataset_name].index
        ), f"Cluster labels misaligned for {dataset_name}"

        assignment = self.dr_meta[dataset_name].copy()
        assignment["cluster"] = labels.astype(int)
        self.assignments[(dataset_name, method, str(setting))] = assignment

        self.metric_rows.append(
            {
                "dataset": dataset_name,
                "method": method,
                "setting": str(setting),
                "n_clusters": int(labels[labels != -1].nunique()),
                "noise_fraction": float((labels == -1).mean()),
                "silhouette": safe_silhouette(features, labels),
                "ari_condition": adjusted_rand_score(assignment["condition"], labels),
                "nmi_condition": normalized_mutual_info_score(assignment["condition"], labels),
            }
        )
        return assignment

    def summarize_cluster_labels(self, dataset_name, method, setting, label_col="condition"):
        key = (dataset_name, method, str(setting))
        assert key in self.assignments, f"Missing cluster assignment: {key}"
        assignment = self.assignments[key]

        summary = (
            assignment.groupby("cluster")
            .agg(
                n_cells=(label_col, "size"),
                dominant_label=(label_col, lambda s: s.value_counts().idxmax()),
                dominant_fraction=(label_col, lambda s: s.value_counts(normalize=True).max()),
            )
            .reset_index()
        )
        summary.insert(0, "dataset", dataset_name)
        summary.insert(1, "method", method)
        summary.insert(2, "setting", str(setting))
        return summary

    def save_method_tables(self, method, best_settings):
        cluster_metrics = pd.DataFrame(self.metric_rows)
        viz.save_table(
            f"10_clustering/{method}_metrics",
            cluster_metrics.query("method == @method").sort_values(
                ["dataset", "silhouette"], ascending=[True, False]
            ),
        )
        if method == "DBSCAN":
            return

        for dataset_name, setting in best_settings.items():
            if setting is None:
                continue
            summary = self.summarize_cluster_labels(dataset_name, method, setting)
            summary["interpretation"] = interpret_cluster_summary(summary)
            self.summary_rows.extend(summary.to_dict("records"))

        cluster_summaries = pd.DataFrame(self.summary_rows)
        viz.save_table(
            f"10_clustering/{method}_cluster_summaries", cluster_summaries.query("method == @method")
        )


def _run_kmeans(cluster_inputs, results):
    best_settings = {}
    models = results.models["KMeans"] = {}

    for dataset_name in DATASET_ORDER:
        X = cluster_inputs[dataset_name]
        best_score = -np.inf
        best_k = None

        for k in CLUSTERING_K_GRID:
            if k >= len(X):
                continue
            model = KMeans(n_clusters=k, n_init=10, random_state=CLUSTERING_RANDOM_STATE)
            labels = model.fit_predict(X)
            models[(dataset_name, k)] = model
            results.record_cluster_result(dataset_name, "KMeans", k, labels, X)
            score = results.metric_rows[-1]["silhouette"]
            if not np.isnan(score) and score > best_score:
                best_score = score
                best_k = k

        assert best_k is not None, f"No valid k-means setting for {dataset_name}"
        best_settings[dataset_name] = best_k

    results.save_method_tables("KMeans", best_settings)
    return best_settings


def _run_full_kmeans(full_cluster_inputs, results):
    best_settings = {}
    models = results.models["KMeans_Full"] = {}

    kmeans_full_start_time = time.perf_counter()
    for dataset_name in DATASET_ORDER:
        X = full_cluster_inputs[dataset_name]
        best_score = -np.inf
        best_k = None

        for k in CLUSTERING_K_GRID:
            if time.perf_counter() - kmeans_full_start_time > CLUSTERING_KMEANS_FULL_RUNTIME_BUDGET_SECONDS:
                print(
                    f"Stopping full-data k-means: exceeded {CLUSTERING_KMEANS_FULL_RUNTIME_BUDGET_SECONDS}s budget."
                )
                break
            if k >= len(X):
                continue

            model = MiniBatchKMeans(
                n_clusters=k,
                batch_size=FULL_KMEANS_BATCH_SIZE,
                n_init=5,
                max_iter=100,
                random_state=CLUSTERING_RANDOM_STATE,
            )
            labels = model.fit_predict(X)
            models[(dataset_name, k)] = model
            results.record_cluster_result(dataset_name, "KMeans_Full", k, labels, X)
            score = results.metric_rows[-1]["silhouette"]
            if not np.isnan(score) and score > best_score:
                best_score = score
                best_k = k

        best_settings[dataset_name] = best_k

    results.save_method_tables("KMeans_Full", best_settings)


def _run_knn_graph(full_cluster_inputs, results):
    best_settings = {}
    models = results.models["KNNGraph_Full"] = {}

    knn_start_time = time.perf_counter()
    for dataset_name in DATASET_ORDER:
        X = full_cluster_inputs[dataset_name]
        best_score = -np.inf
        best_setting = None

        for n_neighbors in KNN_NEIGHBORS_GRID:
            if time.perf_counter() - knn_start_time > CLUSTERING_KNN_RUNTIME_BUDGET_SECONDS:
                print(
                    f"Stopping KNN graph clustering: exceeded {CLUSTERING_KNN_RUNTIME_BUDGET_SECONDS}s budget."
                )
                break
            if n_neighbors >= len(X):
                continue

            nn = NearestNeighbors(n_neighbors=n_neighbors, metric="euclidean", algorithm="auto", n_jobs=-1)
            nn.fit(X)
            distance_graph = nn.kneighbors_graph(X, mode="distance")
            models[(dataset_name, n_neighbors)] = nn

            for distance_quantile in KNN_DISTANCE_QUANTILES:
                graph = distance_graph.copy()
                threshold = np.quantile(graph.data, distance_quantile)
                graph.data = (graph.data <= threshold).astype(np.int8)
                graph.eliminate_zeros()
                graph = graph.maximum(graph.T)  # Symmetric graph gives undirected connected components.
                n_components, labels = connected_components(graph, directed=False, return_labels=True)

                labels = pd.Series(labels, index=X.index)
                component_sizes = labels.value_counts()
                small_components = component_sizes[component_sizes < KNN_MIN_CLUSTER_SIZE].index
                labels = labels.mask(labels.isin(small_components), -1).to_numpy(dtype=int)

                setting = {
                    "n_neighbors": n_neighbors,
                    "distance_quantile": distance_quantile,
                    "min_cluster_size": KNN_MIN_CLUSTER_SIZE,
                }
                results.record_cluster_result(dataset_name, "KNNGraph_Full", setting, labels, X)
                score = results.metric_rows[-1]["silhouette"]
                valid_cluster_count = results.metric_rows[-1]["n_clusters"]
                if valid_cluster_count >= 2 and not np.isnan(score) and score > best_score:
                    best_score = score
                    best_setting = setting

        best_settings[dataset_name] = best_setting

    results.save_method_tables("KNNGraph_Full", best_settings)


def _run_hierarchical(cluster_inputs, results):
    best_settings = {}
    models = results.models["Hierarchical"] = {}

    hierarchical_start_time = time.perf_counter()
    for dataset_name in DATASET_ORDER:
        X = cluster_inputs[dataset_name]
        if len(X) > CLUSTERING_MAX_HIERARCHICAL_CELLS:
            print(
                f"Skipping hierarchical clustering for {dataset_name}: {len(X)} cells exceeds cap {CLUSTERING_MAX_HIERARCHICAL_CELLS}."
            )
            best_settings[dataset_name] = None
            continue

        best_score = -np.inf
        best_k = None

        for k in CLUSTERING_K_GRID:
            if time.perf_counter() - hierarchical_start_time > CLUSTERING_HIERARCHICAL_RUNTIME_BUDGET_SECONDS:
                print(
                    f"Stopping hierarchical clustering: exceeded {CLUSTERING_HIERARCHICAL_RUNTIME_BUDGET_SECONDS}s budget."
                )
                break
            if k >= len(X):
                continue
            model = AgglomerativeClustering(n_clusters=k, linkage="ward")
            labels = model.fit_predict(X)
            models[(dataset_name, k)] = model
            results.record_cluster_result(dataset_name, "Hierarchical", k, labels, X)
            score = results.metric_rows[-1]["silhouette"]
            if not np.isnan(score) and score > best_score:
                best_score = score
                best_k = k

        best_settings[dataset_name] = best_k

    results.save_method_tables("Hierarchical", best_settings)


def _run_dbscan(cluster_inputs, results):
    best_settings = {}

    dbscan_start_time = time.perf_counter()
    for dataset_name in DATASET_ORDER:
        X = cluster_inputs[dataset_name]
        best_score = -np.inf
        best_eps = None

        for eps in DBSCAN_EPS_GRID:
            if time.perf_counter() - dbscan_start_time > CLUSTERING_DBSCAN_RUNTIME_BUDGET_SECONDS:
                print(f"Stopping DBSCAN: exceeded {CLUSTERING_DBSCAN_RUNTIME_BUDGET_SECONDS}s budget.")
                break
            model = DBSCAN(eps=eps, min_samples=DBSCAN_MIN_SAMPLES, n_jobs=-1)
            labels = model.fit_predict(X)
            results.record_cluster_result(
                dataset_name, "DBSCAN", {"eps": eps, "min_samples": DBSCAN_MIN_SAMPLES}, labels, X
            )
            score = results.metric_rows[-1]["silhouette"]
            valid_cluster_count = results.metric_rows[-1]["n_clusters"]
            if valid_cluster_count >= 2 and not np.isnan(score) and score > best_score:
                best_score = score
                best_eps = eps

        best_settings[dataset_name] = best_eps

    results.save_method_tables("DBSCAN", best_settings)


def run_clustering(dr):
    """Run the five clustering comparisons and notebook summaries in order."""
    cluster_inputs = {}
    full_cluster_inputs = {}
    results = ClusteringResults(dr.dr_meta)

    for dataset_name in DATASET_ORDER:
        features, source_name = select_clustering_features(dr, dataset_name)
        full_features, full_source_name = make_full_clustering_features(dr, dataset_name)
        cluster_inputs[dataset_name] = features
        full_cluster_inputs[dataset_name] = full_features
        print(f"{dataset_name:<16}: reduced {features.shape[0]} x {features.shape[1]} from {source_name}")
        print(
            f"{'':<16}  full    {full_features.shape[0]} x {full_features.shape[1]} from {full_source_name}"
        )

    kmeans_best_settings = _run_kmeans(cluster_inputs, results)
    for dataset_name, best_k in kmeans_best_settings.items():
        print(f"{dataset_name}: best k-means setting used for label overlay is k={best_k}")

    viz.plot_best_setting_grid(
        dr.pca_2d_coords,
        results.assignments,
        "KMeans",
        kmeans_best_settings,
        color_by="condition",
        title_suffix="condition overlay, k=",
    )

    _run_full_kmeans(full_cluster_inputs, results)
    _run_knn_graph(full_cluster_inputs, results)
    _run_hierarchical(cluster_inputs, results)
    viz.plot_cluster_dendrograms(cluster_inputs, CLUSTERING_MAX_DENDROGRAM_CELLS, CLUSTERING_RANDOM_STATE)
    _run_dbscan(cluster_inputs, results)

    for dataset_name, best_k in kmeans_best_settings.items():
        print(f"{dataset_name}: best k-means setting used for label overlay is k={best_k}")

    representative_k = max(set(kmeans_best_settings.values()), key=list(kmeans_best_settings.values()).count)
    viz.plot_cluster_grid(
        dr.pca_2d_coords,
        results.assignments,
        "KMeans",
        representative_k,
        color_by="condition",
        title_suffix=f"condition overlay, k={representative_k}",
    )

    for color_by in ["cell_line", "technology"]:
        viz.plot_best_setting_grid(
            dr.pca_2d_coords,
            results.assignments,
            "KMeans",
            kmeans_best_settings,
            color_by=color_by,
            title_suffix=f"{color_by} overlay, k=",
        )

    cluster_summaries = pd.DataFrame(results.summary_rows)
    if cluster_summaries.empty:
        print("No cluster summaries available yet.")
    else:
        viz.save_table(
            "10_clustering/all_cluster_summaries",
            cluster_summaries.sort_values(["dataset", "method", "setting", "cluster"]),
        )

    cluster_metrics = pd.DataFrame(results.metric_rows)

    best_cluster_rows = (
        cluster_metrics.sort_values(["dataset", "method", "silhouette"], ascending=[True, True, False])
        .groupby(["dataset", "method"], as_index=False)
        .head(1)
        .reset_index(drop=True)
    )

    viz.save_table("10_clustering/best_settings", best_cluster_rows)
    viz.plot_cluster_metrics(best_cluster_rows)

    best_cluster_per_dataset = (
        best_cluster_rows.sort_values(["dataset", "silhouette"], ascending=[True, False])
        .groupby("dataset", as_index=False)
        .head(1)
        .reset_index(drop=True)
    )
    best_cluster_lookup = {
        row["dataset"]: (row["method"], row["setting"]) for _, row in best_cluster_per_dataset.iterrows()
    }

    viz.plot_best_clusters(dr.pca_2d_coords, results.assignments, best_cluster_lookup)
    return results

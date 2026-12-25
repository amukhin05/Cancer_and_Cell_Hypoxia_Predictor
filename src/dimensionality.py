"""Prepare per-dataset matrices and fit the representations in Sections 6 and 7."""

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA, KernelPCA, FactorAnalysis, FastICA, MiniBatchSparsePCA
from sklearn.random_projection import GaussianRandomProjection

from . import visualization as viz
from .config import DATASET_ORDER, DR_COMPONENT_GRID, PCA_VARIANCE_THRESHOLDS


@dataclass
class ReductionResults:
    dr_tables: dict
    dr_meta: dict
    pca_scores: dict = field(default_factory=dict)
    pca_2d_coords: dict = field(default_factory=dict)
    umap_embeddings: dict = field(default_factory=dict)
    pca_models: dict = field(default_factory=dict)
    pca_scalers: dict = field(default_factory=dict)
    pca_variance: dict = field(default_factory=dict)
    models: dict = field(default_factory=dict)
    dr_feature_sets: dict = field(default_factory=dict)
    dr_method_status: list = field(default_factory=list)

    def register_dr_features(
        self,
        dataset_name,
        method,
        n_components,
        features,
        supervised=False,
        scaling_required=True,
        details="",
    ):
        assert dataset_name in self.dr_tables, f"Unknown dataset: {dataset_name}"
        assert isinstance(method, str) and method, "method must be a non-empty string"
        assert isinstance(features, pd.DataFrame), "features must be a pandas DataFrame"
        assert int(n_components) > 0, "n_components must be positive"
        assert features.shape[1] == int(n_components), "feature columns must match n_components"
        assert features.index.equals(
            self.dr_meta[dataset_name].index
        ), f"feature index mismatch for {dataset_name}"
        assert np.isfinite(
            features.to_numpy(dtype=np.float32, copy=False)
        ).all(), "features contain NaN or infinite values"

        key = (dataset_name, method, int(n_components))
        self.dr_feature_sets[key] = features
        self.dr_method_status.append(
            {
                "dataset": dataset_name,
                "method": method,
                "n_components": int(n_components),
                "status": "stored",
                "supervised": supervised,
                "scaling_required": scaling_required,
                "n_cells": features.shape[0],
                "n_features_out": features.shape[1],
                "details": details,
            }
        )

    def register_dr_skip(
        self, dataset_name, method, n_components, reason, supervised=False, scaling_required=True
    ):
        assert dataset_name in self.dr_tables, f"Unknown dataset: {dataset_name}"
        assert isinstance(method, str) and method, "method must be a non-empty string"
        assert int(n_components) > 0, "n_components must be positive"
        assert isinstance(reason, str) and reason, "skip reason must be a non-empty string"
        self.dr_method_status.append(
            {
                "dataset": dataset_name,
                "method": method,
                "n_components": int(n_components),
                "status": "skipped",
                "supervised": supervised,
                "scaling_required": scaling_required,
                "n_cells": self.dr_tables[dataset_name].shape[0],
                "n_features_out": np.nan,
                "details": reason,
            }
        )


def make_dr_ready_matrix(dataset_name, genes_by_cells, labels_df, log_transform=True):
    X = genes_by_cells.T.copy()
    X.index = X.index.astype(str)
    X.index.name = "cell_id"
    X.columns = pd.Index(genes_by_cells.index.astype(str)).str.strip().str.strip('"').str.strip("'")

    assert X.shape[1] == 3000, f"{dataset_name}: expected 3000 genes, got {X.shape[1]}"
    assert X.columns.is_unique, f"{dataset_name}: duplicate gene labels"
    assert all(
        pd.api.types.is_numeric_dtype(X[col]) for col in X.columns
    ), f"{dataset_name}: non-numeric expression columns"

    if log_transform:
        X = np.log2(X + 1)

    meta = (
        labels_df.assign(cell_id=labels_df["cell_id"].astype(str))
        .query("dataset == @dataset_name")
        .set_index("cell_id")[["dataset", "cell_line", "technology", "condition"]]
        .reindex(X.index)
    )

    assert X.index.equals(meta.index), f"{dataset_name}: metadata index mismatch"
    assert meta["condition"].notna().all(), f"{dataset_name}: missing condition labels"
    return X, meta


def standardize_matrix_for_pca(X):
    assert isinstance(X, pd.DataFrame), "X must be a pandas DataFrame"
    assert X.shape[0] > 1 and X.shape[1] > 1, "X must have at least two cells and two genes"
    assert X.index.is_unique, "cell index must be unique before PCA"
    assert X.columns.is_unique, "gene columns must be unique before PCA"
    assert np.isfinite(X.to_numpy(dtype=np.float32, copy=False)).all(), "X contains NaN or infinite values"

    values = X.to_numpy(dtype=np.float32, copy=True)
    means = values.mean(axis=0)
    stds = values.std(axis=0)
    stds[stds == 0] = 1.0
    values -= means
    values /= stds

    assert values.shape == X.shape, "standardized matrix shape changed unexpectedly"
    assert np.isfinite(values).all(), "standardization produced NaN or infinite values"
    return values, pd.DataFrame({"mean": means, "std": stds}, index=X.columns)


def feasible_component_grid(X, requested_grid=DR_COMPONENT_GRID):
    assert isinstance(X, pd.DataFrame), "X must be a pandas DataFrame"
    assert all(
        isinstance(k, int) and k > 0 for k in requested_grid
    ), "component grid must contain positive integers"
    max_valid = min(X.shape[0] - 1, X.shape[1])
    assert max_valid >= 1, "at least one component must be feasible"
    return [k for k in requested_grid if k <= max_valid]


def stratified_cell_sample(meta, max_cells, random_state=42):
    assert "condition" in meta.columns, "metadata must contain condition for stratified sampling"
    assert max_cells > 0, "max_cells must be positive"
    if len(meta) <= max_cells:
        return meta.index

    rng = np.random.default_rng(random_state)
    sampled = []
    per_class = max_cells // meta["condition"].nunique()

    for _, idx in meta.groupby("condition").groups.items():
        idx = pd.Index(idx)
        n_take = min(len(idx), per_class)
        sampled.extend(rng.choice(idx.to_numpy(), size=n_take, replace=False).tolist())

    remaining = max_cells - len(sampled)
    if remaining > 0:
        unused = meta.index.difference(pd.Index(sampled))
        sampled.extend(
            rng.choice(unused.to_numpy(), size=min(remaining, len(unused)), replace=False).tolist()
        )

    return pd.Index(sampled)


def stratified_sample_indices(meta, max_cells, random_state=42):
    if len(meta) <= max_cells:
        return np.arange(len(meta))

    rng = np.random.default_rng(random_state)
    sampled_positions = []
    per_class = max_cells // meta["condition"].nunique()

    for condition, idx in meta.groupby("condition").groups.items():
        positions = meta.index.get_indexer(idx)
        n_take = min(len(positions), per_class)
        sampled_positions.extend(rng.choice(positions, size=n_take, replace=False).tolist())

    remaining = max_cells - len(sampled_positions)
    if remaining > 0:
        all_positions = np.arange(len(meta))
        unused = np.setdiff1d(all_positions, np.array(sampled_positions), assume_unique=False)
        sampled_positions.extend(rng.choice(unused, size=min(remaining, len(unused)), replace=False).tolist())

    return np.array(sorted(sampled_positions))


def component_columns(prefix, n_components):
    assert isinstance(prefix, str) and prefix, "prefix must be a non-empty string"
    assert int(n_components) > 0, "n_components must be positive"
    return [f"{prefix}{i}" for i in range(1, int(n_components) + 1)]


def prepare_matrices(downstream_inputs, labels):
    dr_tables = {}
    dr_meta = {}

    for dataset_name, matrix in downstream_inputs.items():
        X_dr, meta_dr = make_dr_ready_matrix(dataset_name, matrix, labels)
        dr_tables[dataset_name] = X_dr
        dr_meta[dataset_name] = meta_dr

    print("DR-ready matrices:")
    for dataset_name, X in dr_tables.items():
        print(f"{dataset_name:<16}: {X.shape[0]} cells x {X.shape[1]} genes")
    return dr_tables, dr_meta


def fit_pca(dr):
    dr_tables, dr_meta = dr.dr_tables, dr.dr_meta
    pca_scores = dr.pca_scores
    pca_variance = dr.pca_variance
    pca_threshold_summary = []

    for dataset_name in DATASET_ORDER:
        X = dr_tables[dataset_name]
        grid = feasible_component_grid(X)
        n_components = max(grid) if grid else min(X.shape[0] - 1, X.shape[1])
        X_scaled, scaler_stats = standardize_matrix_for_pca(X)

        pca = PCA(
            n_components=n_components,
            svd_solver="randomized",
            iterated_power=3,
            random_state=42,
        )
        scores = pca.fit_transform(X_scaled)

        dr.pca_models[dataset_name] = pca
        dr.pca_scalers[dataset_name] = scaler_stats
        pca_scores[dataset_name] = pd.DataFrame(
            scores,
            index=X.index,
            columns=[f"PC{i}" for i in range(1, n_components + 1)],
        )
        pca_variance[dataset_name] = pd.DataFrame(
            {
                "component": np.arange(1, n_components + 1),
                "explained_variance_ratio": pca.explained_variance_ratio_,
                "cumulative_variance": np.cumsum(pca.explained_variance_ratio_),
            }
        )

        row = {"dataset": dataset_name, "fitted_components": n_components, "candidate_grid": grid}
        for threshold in PCA_VARIANCE_THRESHOLDS:
            reached = pca_variance[dataset_name].loc[
                pca_variance[dataset_name]["cumulative_variance"] >= threshold,
                "component",
            ]
            row[f"components_for_{int(threshold * 100)}pct"] = (
                int(reached.iloc[0]) if len(reached) else np.nan
            )
        pca_threshold_summary.append(row)

    pca_threshold_summary = pd.DataFrame(pca_threshold_summary)
    viz.save_table("06_dimensionality/pca_variance_thresholds", pca_threshold_summary)
    viz.plot_pca_variance(
        pca_variance,
        {name: feasible_component_grid(dr_tables[name]) for name in DATASET_ORDER},
        PCA_VARIANCE_THRESHOLDS,
    )

    def attach_pca_metadata(dataset_name, n_components):
        assert dataset_name in pca_scores, f"Missing PCA scores for {dataset_name}"
        assert dataset_name in dr_meta, f"Missing metadata for {dataset_name}"
        assert isinstance(n_components, int) and n_components >= 2, "n_components must be an integer >= 2"
        coord_cols = [f"PC{i}" for i in range(1, n_components + 1)]
        missing_cols = [c for c in coord_cols if c not in pca_scores[dataset_name].columns]
        assert not missing_cols, f"Missing PCA columns for {dataset_name}: {missing_cols}"
        coords = pca_scores[dataset_name][coord_cols].copy()
        joined = coords.join(dr_meta[dataset_name])
        assert joined.index.equals(
            pca_scores[dataset_name].index
        ), f"Metadata join changed row order for {dataset_name}"
        assert (
            joined["condition"].notna().all()
        ), f"Missing condition labels in PCA coordinates for {dataset_name}"
        return joined

    pca_2d_coords = {dataset_name: attach_pca_metadata(dataset_name, 2) for dataset_name in DATASET_ORDER}
    pca_3d_coords = {dataset_name: attach_pca_metadata(dataset_name, 3) for dataset_name in DATASET_ORDER}
    viz.plot_pca_coordinates(pca_2d_coords, pca_3d_coords, pca_variance)
    dr.pca_2d_coords = pca_2d_coords


def fit_umap(umap, pca_scores, dr_meta):
    umap_grid = [
        {"n_neighbors": 10, "min_dist": 0.01},
        {"n_neighbors": 15, "min_dist": 0.01},
        {"n_neighbors": 30, "min_dist": 0.10},
    ]
    default_umap_params = {"n_neighbors": 15, "min_dist": 0.01}
    max_umap_fit_cells = 5000
    umap_max_large_dataset_settings = 1

    umap_input_components = {
        dataset_name: min(32, pca_scores[dataset_name].shape[1]) for dataset_name in DATASET_ORDER
    }

    umap_embeddings = {}
    umap_status = []

    if umap is None:
        print("UMAP is not installed. Install `umap-learn` to run Section 6.4.")
    else:
        for dataset_name in DATASET_ORDER:
            assert dataset_name in pca_scores, f"Missing PCA scores for {dataset_name}"
            assert dataset_name in dr_meta, f"Missing metadata for {dataset_name}"

            settings_to_run = umap_grid
            if len(pca_scores[dataset_name]) > max_umap_fit_cells:
                settings_to_run = [default_umap_params]

            skipped_settings = [p for p in umap_grid if p not in settings_to_run]
            for params in skipped_settings:
                umap_status.append(
                    {
                        "dataset": dataset_name,
                        "n_neighbors": params["n_neighbors"],
                        "min_dist": params["min_dist"],
                        "status": "skipped",
                        "n_cells_embedded": 0,
                        "details": f"Skipped for large dataset; only {umap_max_large_dataset_settings} default UMAP setting is run",
                    }
                )

            sample_index = stratified_cell_sample(dr_meta[dataset_name], max_umap_fit_cells)
            X_pca = pca_scores[dataset_name].loc[sample_index].iloc[:, : umap_input_components[dataset_name]]
            assert X_pca.shape[1] >= 2, f"{dataset_name}: UMAP needs at least two PCA input dimensions"
            assert X_pca.index.equals(
                dr_meta[dataset_name].loc[sample_index].index
            ), f"{dataset_name}: UMAP sample metadata mismatch"

            for params in settings_to_run:
                key = (dataset_name, params["n_neighbors"], params["min_dist"])
                reducer = umap.UMAP(
                    n_components=2,
                    metric="euclidean",
                    n_epochs=150,
                    low_memory=True,
                    random_state=42,
                    **params,
                )
                embedding = reducer.fit_transform(X_pca)
                assert embedding.shape == (len(X_pca), 2), f"{dataset_name}: unexpected UMAP embedding shape"

                umap_embeddings[key] = pd.DataFrame(
                    embedding,
                    index=X_pca.index,
                    columns=["UMAP1", "UMAP2"],
                ).join(dr_meta[dataset_name].loc[X_pca.index])
                umap_status.append(
                    {
                        "dataset": dataset_name,
                        "n_neighbors": params["n_neighbors"],
                        "min_dist": params["min_dist"],
                        "status": "stored",
                        "n_cells_embedded": len(X_pca),
                        "details": f"UMAP fitted on stratified sample of at most {max_umap_fit_cells} cells using {umap_input_components[dataset_name]} PCs",
                    }
                )

        umap_status_df = pd.DataFrame(umap_status)
        viz.save_table("06_dimensionality/umap_status", umap_status_df)
    viz.plot_umap(umap, umap_embeddings, umap_input_components, default_umap_params)
    return umap_embeddings


def choose_components(pca_scores, pca_variance):
    requested_component_grid = DR_COMPONENT_GRID

    component_grid_by_dataset = {
        dataset_name: [k for k in requested_component_grid if k <= pca_scores[dataset_name].shape[1]]
        for dataset_name in DATASET_ORDER
    }

    component_choice_rows = []
    for dataset_name in DATASET_ORDER:
        variance = pca_variance[dataset_name]
        row = {
            "dataset": dataset_name,
            "available_components": pca_scores[dataset_name].shape[1],
            "candidate_grid": component_grid_by_dataset[dataset_name],
        }
        for threshold in PCA_VARIANCE_THRESHOLDS:
            reached = variance.loc[variance["cumulative_variance"] >= threshold, "component"]
            row[f"components_for_{int(threshold * 100)}pct_variance"] = (
                int(reached.iloc[0]) if len(reached) else np.nan
            )
        component_choice_rows.append(row)

    component_choice_summary = pd.DataFrame(component_choice_rows)
    viz.save_table("06_dimensionality/component_choice", component_choice_summary)

    viz.save_table(
        "06_dimensionality/component_grids",
        pd.DataFrame(component_grid_by_dataset.items(), columns=["dataset", "candidate_grid"]),
    )
    return component_grid_by_dataset


def _register_pca(dr, component_grid_by_dataset):
    for dataset_name in DATASET_ORDER:
        for n_components in component_grid_by_dataset[dataset_name]:
            features = dr.pca_scores[dataset_name].iloc[:, :n_components].copy()
            features.columns = component_columns("PCA", n_components)
            dr.register_dr_features(
                dataset_name,
                "PCA",
                n_components,
                features,
                supervised=False,
                scaling_required=True,
                details="Baseline PCA scores from Section 6.2",
            )

    viz.save_table("07_dr_methods/pca_status_preview", pd.DataFrame(dr.dr_method_status).tail())


def _register_kernel_pca(dr, component_grid_by_dataset):
    kernel_pca_kernels = [
        {"kernel": "linear"},
        {"kernel": "poly", "degree": 2, "coef0": 1.0, "gamma": None},
    ]
    max_kernel_pca_cells = 1500

    for dataset_name in DATASET_ORDER:
        X = dr.dr_tables[dataset_name]
        if X.shape[0] > max_kernel_pca_cells:
            for kernel_cfg in kernel_pca_kernels:
                method_name = f"KernelPCA_{kernel_cfg['kernel']}"
                for n_components in component_grid_by_dataset[dataset_name]:
                    dr.register_dr_skip(
                        dataset_name,
                        method_name,
                        n_components,
                        reason=f"Skipped: {X.shape[0]} cells exceeds max_kernel_pca_cells={max_kernel_pca_cells}",
                        supervised=False,
                        scaling_required=True,
                    )
            continue

        X_scaled, _ = standardize_matrix_for_pca(X)
        for kernel_cfg in kernel_pca_kernels:
            method_name = f"KernelPCA_{kernel_cfg['kernel']}"
            for n_components in component_grid_by_dataset[dataset_name]:
                model = KernelPCA(
                    n_components=n_components,
                    fit_inverse_transform=False,
                    eigen_solver="auto",
                    random_state=42,
                    **kernel_cfg,
                )
                transformed = model.fit_transform(X_scaled)
                features = pd.DataFrame(
                    transformed,
                    index=X.index,
                    columns=component_columns("KPCA", n_components),
                )
                dr.models[(dataset_name, method_name, n_components)] = model
                dr.register_dr_features(
                    dataset_name,
                    method_name,
                    n_components,
                    features,
                    supervised=False,
                    scaling_required=True,
                    details=f"KernelPCA with {kernel_cfg}",
                )

    viz.save_table(
        "07_dr_methods/kernel_pca_status_preview",
        pd.DataFrame(dr.dr_method_status).query("method.str.startswith('KernelPCA')", engine="python").tail(),
    )


def _register_factor_analysis(dr, component_grid_by_dataset):
    max_factor_analysis_cells = 5000

    for dataset_name in DATASET_ORDER:
        X = dr.dr_tables[dataset_name]
        if X.shape[0] > max_factor_analysis_cells:
            for n_components in component_grid_by_dataset[dataset_name]:
                dr.register_dr_skip(
                    dataset_name,
                    "FactorAnalysis",
                    n_components,
                    reason=f"Skipped: {X.shape[0]} cells exceeds max_factor_analysis_cells={max_factor_analysis_cells}",
                    supervised=False,
                    scaling_required=True,
                )
            continue

        X_scaled, _ = standardize_matrix_for_pca(X)
        for n_components in component_grid_by_dataset[dataset_name]:
            model = FactorAnalysis(n_components=n_components, random_state=42)
            transformed = model.fit_transform(X_scaled)
            features = pd.DataFrame(
                transformed,
                index=X.index,
                columns=component_columns("FA", n_components),
            )
            dr.models[(dataset_name, "FactorAnalysis", n_components)] = model
            dr.register_dr_features(
                dataset_name,
                "FactorAnalysis",
                n_components,
                features,
                supervised=False,
                scaling_required=True,
                details="sklearn FactorAnalysis used as practical PPCA-style model",
            )

    viz.save_table(
        "07_dr_methods/factor_analysis_status_preview",
        pd.DataFrame(dr.dr_method_status).query("method == 'FactorAnalysis'").tail(),
    )


def _register_pls_da(dr, component_grid_by_dataset):
    max_pls_components = 128
    max_pls_input_pcs = 512
    pls_da_runtime_budget_seconds = 180
    pls_da_start_time = time.perf_counter()

    for dataset_name in DATASET_ORDER:
        y = (
            dr.dr_meta[dataset_name]["condition"]
            .map({"Normoxia": 0, "Hypoxia": 1})
            .to_numpy(dtype=np.float32)
        )
        max_input_pcs = min(max_pls_input_pcs, dr.pca_scores[dataset_name].shape[1])
        X_pls_input = (
            dr.pca_scores[dataset_name].iloc[:, :max_input_pcs].to_numpy(dtype=np.float32, copy=True)
        )

        fitted_component_counts = sorted(
            {
                min(k, max_pls_components, X_pls_input.shape[0] - 1, X_pls_input.shape[1])
                for k in component_grid_by_dataset[dataset_name]
                if min(k, max_pls_components, X_pls_input.shape[0] - 1, X_pls_input.shape[1]) >= 1
            }
        )

        for requested_components in component_grid_by_dataset[dataset_name]:
            if requested_components > max_pls_components:
                dr.register_dr_skip(
                    dataset_name,
                    "PLS_DA",
                    requested_components,
                    reason=f"Skipped: requested components exceed max_pls_components={max_pls_components}",
                    supervised=True,
                    scaling_required=True,
                )

        for n_pls in fitted_component_counts:
            if time.perf_counter() - pls_da_start_time > pls_da_runtime_budget_seconds:
                dr.register_dr_skip(
                    dataset_name,
                    "PLS_DA",
                    n_pls,
                    reason=f"Stopped: section runtime exceeded {pls_da_runtime_budget_seconds}s budget",
                    supervised=True,
                    scaling_required=True,
                )
                continue

            model = PLSRegression(n_components=n_pls, scale=False, max_iter=300, tol=1e-5)
            transformed = model.fit_transform(X_pls_input, y)[0]
            features = pd.DataFrame(
                transformed,
                index=dr.pca_scores[dataset_name].index,
                columns=component_columns("PLS", n_pls),
            )
            dr.models[(dataset_name, "PLS_DA", n_pls)] = model
            dr.register_dr_features(
                dataset_name,
                "PLS_DA",
                n_pls,
                features,
                supervised=True,
                scaling_required=True,
                details=(
                    f"Fitted on first {max_input_pcs} PCA scores; "
                    f"max_iter=300, tol=1e-5, cap={max_pls_components}"
                ),
            )

    viz.save_table(
        "07_dr_methods/pls_da_status_preview",
        pd.DataFrame(dr.dr_method_status).query("method == 'PLS_DA'").tail(),
    )


def _register_ica(dr, component_grid_by_dataset):
    max_ica_cells = 5000
    max_ica_components = max(DR_COMPONENT_GRID)

    for dataset_name in DATASET_ORDER:
        X = dr.dr_tables[dataset_name]
        if X.shape[0] > max_ica_cells:
            for n_components in component_grid_by_dataset[dataset_name]:
                dr.register_dr_skip(
                    dataset_name,
                    "FastICA",
                    n_components,
                    reason=f"Skipped: {X.shape[0]} cells exceeds max_ica_cells={max_ica_cells}",
                    supervised=False,
                    scaling_required=True,
                )
            continue

        X_scaled, _ = standardize_matrix_for_pca(X)
        for n_components in component_grid_by_dataset[dataset_name]:
            n_ica = min(n_components, max_ica_components, X.shape[0] - 1, X.shape[1])
            model = FastICA(
                n_components=n_ica,
                random_state=42,
                max_iter=500,
                tol=1e-3,
                whiten="unit-variance",
            )
            transformed = model.fit_transform(X_scaled)
            features = pd.DataFrame(
                transformed,
                index=X.index,
                columns=component_columns("IC", n_ica),
            )
            dr.models[(dataset_name, "FastICA", n_ica)] = model
            dr.register_dr_features(
                dataset_name,
                "FastICA",
                n_ica,
                features,
                supervised=False,
                scaling_required=True,
                details=f"requested {n_components}, fitted {n_ica}; max_iter=500, tol=1e-3",
            )

    viz.save_table(
        "07_dr_methods/fast_ica_status_preview",
        pd.DataFrame(dr.dr_method_status).query("method == 'FastICA'").tail(),
    )


def _register_sparse_pca(dr, component_grid_by_dataset):
    max_sparse_pca_components = 128
    max_sparse_pca_input_pcs = 512
    max_sparse_pca_fit_cells = 5000
    sparse_pca_batch_size = 512
    sparse_pca_runtime_budget_seconds = 240

    sparse_pca_start_time = time.perf_counter()

    for dataset_name in DATASET_ORDER:
        max_input_pcs = min(max_sparse_pca_input_pcs, dr.pca_scores[dataset_name].shape[1])
        X_sparse_input = (
            dr.pca_scores[dataset_name].iloc[:, :max_input_pcs].to_numpy(dtype=np.float32, copy=True)
        )
        fit_positions = stratified_sample_indices(dr.dr_meta[dataset_name], max_sparse_pca_fit_cells)
        X_fit = X_sparse_input[fit_positions]

        fitted_component_counts = sorted(
            {
                min(k, max_sparse_pca_components, X_fit.shape[0] - 1, X_fit.shape[1])
                for k in component_grid_by_dataset[dataset_name]
                if k <= max_sparse_pca_components
                and min(k, max_sparse_pca_components, X_fit.shape[0] - 1, X_fit.shape[1]) >= 1
            }
        )

        for requested_components in component_grid_by_dataset[dataset_name]:
            if requested_components > max_sparse_pca_components:
                dr.register_dr_skip(
                    dataset_name,
                    "MiniBatchSparsePCA",
                    requested_components,
                    reason=f"Skipped: requested components exceed max_sparse_pca_components={max_sparse_pca_components}",
                    supervised=False,
                    scaling_required=True,
                )

        for n_sparse in fitted_component_counts:
            if time.perf_counter() - sparse_pca_start_time > sparse_pca_runtime_budget_seconds:
                dr.register_dr_skip(
                    dataset_name,
                    "MiniBatchSparsePCA",
                    n_sparse,
                    reason=f"Stopped: section runtime exceeded {sparse_pca_runtime_budget_seconds}s budget",
                    supervised=False,
                    scaling_required=True,
                )
                continue

            model = MiniBatchSparsePCA(
                n_components=n_sparse,
                alpha=1.0,
                ridge_alpha=0.01,
                batch_size=sparse_pca_batch_size,
                max_iter=100,
                method="cd",
                tol=1e-3,
                max_no_improvement=10,
                random_state=42,
                n_jobs=-1,
            )
            model.fit(X_fit)
            transformed = model.transform(X_sparse_input)
            features = pd.DataFrame(
                transformed,
                index=dr.pca_scores[dataset_name].index,
                columns=component_columns("MBSPCA", n_sparse),
            )
            dr.models[(dataset_name, "MiniBatchSparsePCA", n_sparse)] = model
            dr.register_dr_features(
                dataset_name,
                "MiniBatchSparsePCA",
                n_sparse,
                features,
                supervised=False,
                scaling_required=True,
                details=(
                    f"Fitted on {len(fit_positions)} stratified cells using first {max_input_pcs} PCA scores; "
                    f"transformed all cells; alpha=1.0, method=cd, batch_size={sparse_pca_batch_size}, max_iter=100"
                ),
            )

    viz.save_table(
        "07_dr_methods/sparse_pca_status_preview",
        pd.DataFrame(dr.dr_method_status).query("method == 'MiniBatchSparsePCA'").tail(),
    )


def _register_random_projection(dr):
    random_projection_components = DR_COMPONENT_GRID

    for dataset_name in DATASET_ORDER:
        X = dr.dr_tables[dataset_name]
        X_scaled, _ = standardize_matrix_for_pca(X)
        valid_components = [k for k in random_projection_components if k < X.shape[1]]

        for n_components in valid_components:
            model = GaussianRandomProjection(n_components=n_components, random_state=42)
            transformed = model.fit_transform(X_scaled)
            features = pd.DataFrame(
                transformed,
                index=X.index,
                columns=component_columns("RP", n_components),
            )
            dr.models[(dataset_name, "RandomProjection", n_components)] = model
            dr.register_dr_features(
                dataset_name,
                "RandomProjection",
                n_components,
                features,
                supervised=False,
                scaling_required=True,
                details="Gaussian random projection baseline; random_state=42",
            )

    viz.save_table("07_dr_methods/random_projection_status_preview", pd.DataFrame(dr.dr_method_status).tail())


def run_dimensionality(data, umap) -> ReductionResults:
    """Fit the notebook's methods in order, retaining their time and size limits."""
    dr_tables, dr_meta = prepare_matrices(data.downstream_inputs, data.labels)
    dr = ReductionResults(dr_tables, dr_meta)
    fit_pca(dr)
    dr.umap_embeddings = fit_umap(umap, dr.pca_scores, dr.dr_meta)
    component_grid_by_dataset = choose_components(dr.pca_scores, dr.pca_variance)

    _register_pca(dr, component_grid_by_dataset)
    _register_kernel_pca(dr, component_grid_by_dataset)
    _register_factor_analysis(dr, component_grid_by_dataset)
    _register_pls_da(dr, component_grid_by_dataset)
    _register_ica(dr, component_grid_by_dataset)
    _register_sparse_pca(dr, component_grid_by_dataset)
    _register_random_projection(dr)
    return dr

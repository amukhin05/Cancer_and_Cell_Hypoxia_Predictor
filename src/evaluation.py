"""Check and report feature availability across dimension-reduction methods (Section 8)."""

import pandas as pd

from . import visualization as viz


def evaluate_dimensionality(dr):
    dr_method_status = dr.dr_method_status
    dr_feature_sets = dr.dr_feature_sets
    dr_meta = dr.dr_meta
    status_columns = [
        "dataset",
        "method",
        "n_components",
        "status",
        "supervised",
        "scaling_required",
        "n_cells",
        "n_features_out",
        "details",
    ]

    dr_method_summary = pd.DataFrame(dr_method_status)
    if dr_method_summary.empty:
        dr_method_summary = pd.DataFrame(columns=status_columns)
    else:
        dr_method_summary = dr_method_summary.reindex(columns=status_columns)
        dr_method_summary = dr_method_summary.sort_values(
            ["dataset", "method", "n_components", "status"],
            kind="stable",
        ).reset_index(drop=True)

    viz.save_table("07_dr_methods/all_settings", dr_method_summary)

    # Cross-check registry metadata against the actual saved feature matrices.
    for key, features in dr_feature_sets.items():
        dataset_name, method, n_components = key
        assert features.index.equals(dr_meta[dataset_name].index), f"Index mismatch for {key}"
        assert features.shape[1] == int(n_components), f"Feature count mismatch for {key}"

    available_feature_sets = (
        dr_method_summary.query("status == 'stored'")
        .groupby(["dataset", "method"], as_index=False)
        .agg(
            component_settings=("n_components", lambda s: sorted(s.astype(int).unique().tolist())),
            max_components=("n_components", "max"),
            n_feature_sets=("n_components", "size"),
            supervised=("supervised", "first"),
            scaling_required=("scaling_required", "first"),
        )
    )

    skip_summary = (
        dr_method_summary.query("status == 'skipped'")
        .groupby(["dataset", "method", "details"], as_index=False)
        .agg(skipped_settings=("n_components", lambda s: sorted(s.astype(int).unique().tolist())))
    )

    method_availability = pd.crosstab(
        dr_method_summary["method"],
        dr_method_summary["status"],
    ).reset_index()

    viz.save_table("08_evaluation/available_feature_sets", available_feature_sets)
    viz.save_table("08_evaluation/method_availability", method_availability)

    if not skip_summary.empty:
        viz.save_table("08_evaluation/skipped_settings", skip_summary)

    print(f"Total stored feature sets: {len(dr_feature_sets)}")
    viz.plot_dr_feature_availability(available_feature_sets)
    viz.plot_best_available_dr_visuals(dr.umap_embeddings, dr.pca_2d_coords)
    return dr_method_summary, available_feature_sets, method_availability, skip_summary

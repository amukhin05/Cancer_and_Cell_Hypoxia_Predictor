"""Gene selection, consensus biomarkers and leave-one-dataset-out evaluation (section 13)."""

from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from . import visualization as viz
from .config import DATASET_ORDER


def _select_genes(supervised_data, best_supervised_searches, transfer_model):
    gene_counter = Counter()
    dataset_selected_genes = {}
    skipped_gene_selection = []

    for dataset in DATASET_ORDER:
        X, y = supervised_data[dataset]
        key = (dataset, transfer_model)

        if key not in best_supervised_searches:
            skipped_gene_selection.append(
                {
                    "dataset": dataset,
                    "model": transfer_model,
                    "reason": "model not found in best_supervised_searches",
                }
            )
            print(f"Skipping {dataset}: {transfer_model} was not fitted.")
            continue

        model = clone(best_supervised_searches[key].best_estimator_)

        model.fit(X, y)

        if not hasattr(model, "named_steps"):
            skipped_gene_selection.append(
                {"dataset": dataset, "model": transfer_model, "reason": "model is not a pipeline"}
            )
            print(f"Skipping {dataset}: model is not a pipeline.")
            continue

        if "select" not in model.named_steps:
            skipped_gene_selection.append(
                {
                    "dataset": dataset,
                    "model": transfer_model,
                    "reason": "pipeline has no select step",
                }
            )
            print(f"Skipping {dataset}: pipeline has no 'select' step.")
            continue

        selector = model.named_steps["select"]

        if not hasattr(selector, "get_support"):
            skipped_gene_selection.append(
                {
                    "dataset": dataset,
                    "model": transfer_model,
                    "reason": "selector does not support get_support",
                }
            )
            print(f"Skipping {dataset}: selector has no get_support().")
            continue

        selected_genes = X.columns[selector.get_support()].tolist()
        dataset_selected_genes[dataset] = selected_genes
        gene_counter.update(selected_genes)

        print(f"{dataset}: selected {len(selected_genes)} genes")

    skipped_gene_selection_df = pd.DataFrame(skipped_gene_selection)

    if len(skipped_gene_selection_df) > 0:
        viz.save_table("13_feature_stability/skipped_datasets", skipped_gene_selection_df)

    return gene_counter, dataset_selected_genes


def _find_consensus_genes(gene_counter, dataset_selected_genes):
    jaccard_results = []

    for ds1, ds2 in combinations(DATASET_ORDER, 2):
        genes1 = set(dataset_selected_genes[ds1])
        genes2 = set(dataset_selected_genes[ds2])

        intersection = len(genes1 & genes2)
        union = len(genes1 | genes2)

        jaccard = intersection / union if union > 0 else 0
        jaccard_results.append({"dataset_1": ds1, "dataset_2": ds2, "jaccard": jaccard})

    jaccard_df = pd.DataFrame(jaccard_results)

    viz.save_table(
        "13_feature_stability/pairwise_gene_overlap", jaccard_df.sort_values("jaccard", ascending=False)
    )

    similarity_matrix = pd.DataFrame(index=DATASET_ORDER, columns=DATASET_ORDER, dtype=float)

    for ds1 in DATASET_ORDER:
        for ds2 in DATASET_ORDER:
            g1 = set(dataset_selected_genes[ds1])
            g2 = set(dataset_selected_genes[ds2])
            similarity_matrix.loc[ds1, ds2] = len(g1 & g2) / len(g1 | g2)

    viz.plot_gene_similarity(similarity_matrix)

    gene_frequency_df = pd.DataFrame(gene_counter.items(), columns=["gene", "frequency"]).sort_values(
        ["frequency", "gene"], ascending=[False, True]
    )

    viz.save_table("13_feature_stability/top_50_genes", gene_frequency_df.head(50))

    universal_genes = gene_frequency_df[gene_frequency_df["frequency"] == len(DATASET_ORDER)]

    print(f"{len(universal_genes)} genes appeared in all " f"{len(DATASET_ORDER)} datasets.")

    viz.save_table("13_feature_stability/universal_genes", universal_genes)

    viz.plot_gene_frequency(gene_frequency_df)

    CONSENSUS_THRESHOLD = 3

    consensus_genes = gene_frequency_df.query("frequency >= @CONSENSUS_THRESHOLD")["gene"].tolist()

    print(f"{len(consensus_genes)} consensus genes " f"(appearing in >= {CONSENSUS_THRESHOLD} datasets)")

    viz.save_table("13_feature_stability/consensus_genes", pd.DataFrame({"gene": consensus_genes}))

    return consensus_genes


def _evaluate_consensus(supervised_data, consensus_genes, supervised_results_df):
    consensus_results = []

    for dataset in DATASET_ORDER:
        X, y = supervised_data[dataset]

        available_genes = [g for g in consensus_genes if g in X.columns]
        X_sig = X[available_genes]

        clf = LogisticRegression(max_iter=5000, class_weight="balanced", random_state=42)

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        y_prob = cross_val_predict(clf, X_sig, y, cv=cv, method="predict_proba")[:, 1]

        y_pred = (y_prob >= 0.5).astype(int)

        consensus_results.append(
            {
                "dataset": dataset,
                "n_genes": len(available_genes),
                "accuracy": accuracy_score(y, y_pred),
                "f1": f1_score(y, y_pred),
                "roc_auc": roc_auc_score(y, y_prob),
            }
        )

    consensus_results_df = pd.DataFrame(consensus_results)

    viz.save_table("13_feature_stability/consensus_performance", consensus_results_df)

    best_accuracy = supervised_results_df.groupby("dataset")["mean_accuracy"].max()
    accuracy_comparison = consensus_results_df[["dataset", "accuracy"]].copy()
    accuracy_comparison["best_accuracy"] = accuracy_comparison["dataset"].map(best_accuracy)
    accuracy_comparison["accuracy_loss"] = (
        accuracy_comparison["best_accuracy"] - accuracy_comparison["accuracy"]
    )

    viz.save_table("13_feature_stability/accuracy_comparison", accuracy_comparison)

    best_f1 = supervised_results_df.groupby("dataset")["mean_f1"].max()
    f1_comparison = consensus_results_df[["dataset", "f1"]].copy()
    f1_comparison["best_f1"] = f1_comparison["dataset"].map(best_f1)
    f1_comparison["f1_loss"] = f1_comparison["best_f1"] - f1_comparison["f1"]

    viz.save_table("13_feature_stability/f1_comparison", f1_comparison)

    best_auc = supervised_results_df.groupby("dataset")["mean_roc_auc"].max()
    auc_comparison = consensus_results_df[["dataset", "roc_auc"]].copy()
    auc_comparison["best_roc_auc"] = auc_comparison["dataset"].map(best_auc)
    auc_comparison["roc_auc_loss"] = auc_comparison["best_roc_auc"] - auc_comparison["roc_auc"]

    viz.save_table("13_feature_stability/roc_auc_comparison", auc_comparison)

    return consensus_results_df


def _evaluate_held_out_datasets(supervised_data, consensus_genes):
    X_all_list = []
    y_all_list = []
    dataset_labels = []

    for dataset in DATASET_ORDER:
        X, y = supervised_data[dataset]
        available = [g for g in consensus_genes if g in X.columns]

        X_sub = X[available].copy()
        X_sub = X_sub.reindex(columns=consensus_genes, fill_value=0)

        X_all_list.append(X_sub)
        y_all_list.append(y)

        dataset_labels.extend([dataset] * len(y))

    X_all = pd.concat(X_all_list)
    y_all = np.concatenate(y_all_list)
    dataset_labels = np.array(dataset_labels)

    lodo_results = []

    for held_out in DATASET_ORDER:
        print(f"\nTesting on {held_out}")

        train_mask = dataset_labels != held_out
        test_mask = dataset_labels == held_out

        X_train = X_all.loc[train_mask]
        X_test = X_all.loc[test_mask]

        y_train = y_all[train_mask]
        y_test = y_all[test_mask]

        clf = LogisticRegression(max_iter=5000, class_weight="balanced", random_state=42)

        clf.fit(X_train, y_train)

        y_prob = clf.predict_proba(X_test)[:, 1]
        y_pred = clf.predict(X_test)

        lodo_results.append(
            {
                "held_out_dataset": held_out,
                "accuracy": accuracy_score(y_test, y_pred),
                "f1": f1_score(y_test, y_pred),
                "roc_auc": roc_auc_score(y_test, y_prob),
            }
        )

    lodo_df = pd.DataFrame(lodo_results)

    viz.save_table("13_feature_stability/leave_one_dataset_out", lodo_df)

    return lodo_df


def _compare_generalization(consensus_results_df, lodo_df):
    within_accuracy = dict(zip(consensus_results_df["dataset"], consensus_results_df["accuracy"]))
    within_f1 = dict(zip(consensus_results_df["dataset"], consensus_results_df["f1"]))
    within_auc = dict(zip(consensus_results_df["dataset"], consensus_results_df["roc_auc"]))

    gap_df = lodo_df.copy()
    gap_df["within_accuracy"] = gap_df["held_out_dataset"].map(within_accuracy)
    gap_df["within_f1"] = gap_df["held_out_dataset"].map(within_f1)
    gap_df["within_roc_auc"] = gap_df["held_out_dataset"].map(within_auc)
    gap_df["accuracy_gap"] = gap_df["within_accuracy"] - gap_df["accuracy"]
    gap_df["f1_gap"] = gap_df["within_f1"] - gap_df["f1"]
    gap_df["roc_auc_gap"] = gap_df["within_roc_auc"] - gap_df["roc_auc"]

    accuracy_gap_df = gap_df[["held_out_dataset", "accuracy", "within_accuracy", "accuracy_gap"]].sort_values(
        "accuracy_gap", ascending=False
    )

    viz.save_table("13_feature_stability/accuracy_gap", accuracy_gap_df)

    f1_gap_df = gap_df[["held_out_dataset", "f1", "within_f1", "f1_gap"]].sort_values(
        "f1_gap", ascending=False
    )

    viz.save_table("13_feature_stability/f1_gap", f1_gap_df)

    auc_gap_df = gap_df[["held_out_dataset", "roc_auc", "within_roc_auc", "roc_auc_gap"]].sort_values(
        "roc_auc_gap", ascending=False
    )

    viz.save_table("13_feature_stability/roc_auc_gap", auc_gap_df)

    viz.plot_generalization_gaps(gap_df)

    return gap_df


def run_feature_stability(classification, transfer_model):
    """Measure gene-set overlap and compare within-dataset and held-out performance."""
    supervised_data = classification.supervised_data
    gene_counter, dataset_selected_genes = _select_genes(
        supervised_data, classification.best_supervised_searches, transfer_model
    )
    consensus_genes = _find_consensus_genes(gene_counter, dataset_selected_genes)
    consensus_results_df = _evaluate_consensus(
        supervised_data, consensus_genes, classification.supervised_results_df
    )
    lodo_df = _evaluate_held_out_datasets(supervised_data, consensus_genes)
    gap_df = _compare_generalization(consensus_results_df, lodo_df)
    return consensus_genes, consensus_results_df, lodo_df, gap_df

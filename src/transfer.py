"""Pairwise transfer (section 12) and multi-dataset training (section 14)."""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu, spearmanr
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from . import visualization as viz
from .config import DATASET_ORDER


dataset_info = {
    "MCF7_SmartSeq": ("MCF7", "SmartSeq"),
    "MCF7_DropSeq": ("MCF7", "DropSeq"),
    "HCC1806_SmartSeq": ("HCC1806", "SmartSeq"),
    "HCC1806_DropSeq": ("HCC1806", "DropSeq"),
}


def transfer_category(train_ds, test_ds):
    train_cell, train_tech = dataset_info[train_ds]
    test_cell, test_tech = dataset_info[test_ds]

    if train_ds == test_ds:
        return "Within Dataset"
    if train_cell == test_cell and train_tech != test_tech:
        return "Technology Shift"
    if train_cell != test_cell and train_tech == test_tech:
        return "Cell-Type Shift"

    return "Cell + Technology Shift"


def _select_transfer_model(supervised_results_df, best_supervised_searches):
    available_models = []

    for model_name in supervised_results_df["model"].unique():
        works_for_all = True

        for dataset in DATASET_ORDER:
            key = (dataset, model_name)
            if key not in best_supervised_searches:
                works_for_all = False
                break

            estimator = best_supervised_searches[key].best_estimator_
            if not hasattr(estimator, "named_steps"):
                works_for_all = False
                break

            if "select" not in estimator.named_steps:
                works_for_all = False
                break

        if works_for_all:
            available_models.append(model_name)

    print("Models available for all datasets with feature selection:")
    print(available_models)

    robust_model_summary = (
        supervised_results_df.query("status == 'OK' and model in @available_models")
        .groupby("model")
        .agg(
            mean_cv_roc_auc=("mean_roc_auc", "mean"),
            mean_cv_f1=("mean_f1", "mean"),
            mean_cv_balanced_accuracy=("mean_balanced_accuracy", "mean"),
            mean_cv_accuracy=("mean_accuracy", "mean"),
            n_datasets=("dataset", "nunique"),
        )
        .reset_index()
    )

    robust_model_summary["selection_score"] = (
        0.50 * robust_model_summary["mean_cv_roc_auc"]
        + 0.25 * robust_model_summary["mean_cv_f1"]
        + 0.25 * robust_model_summary["mean_cv_balanced_accuracy"]
    )

    robust_model_summary = robust_model_summary.sort_values("selection_score", ascending=False)
    viz.save_table("12_transfer/model_selection", robust_model_summary)

    transfer_model = robust_model_summary.iloc[0]["model"]

    print("Final selected TRANSFER_MODEL:", transfer_model)

    return transfer_model


def _evaluate_pairs(supervised_data, best_supervised_searches, transfer_model):
    transfer_results = []

    for train_dataset in DATASET_ORDER:
        for test_dataset in DATASET_ORDER:
            X_train, y_train = supervised_data[train_dataset]
            X_test, y_test = supervised_data[test_dataset]

            shared_genes = sorted(set(X_train.columns) & set(X_test.columns))

            print(f"{train_dataset} -> {test_dataset} | " f"{len(shared_genes)} shared genes")

            if len(shared_genes) < 50:
                print("Skipped (too few shared genes)")
                continue

            X_train_shared = X_train[shared_genes]
            X_test_shared = X_test[shared_genes]

            if (train_dataset, transfer_model) not in best_supervised_searches:
                print(f"Skipped: {transfer_model} was not fitted for {train_dataset}")
                continue

            model = clone(best_supervised_searches[(train_dataset, transfer_model)].best_estimator_)

            model.fit(X_train_shared, y_train)

            y_pred = model.predict(X_test_shared)

            if hasattr(model, "predict_proba"):
                y_score = model.predict_proba(X_test_shared)[:, 1]
            else:
                y_score = model.decision_function(X_test_shared)

            transfer_results.append(
                {
                    "train_dataset": train_dataset,
                    "test_dataset": test_dataset,
                    "shared_genes": len(shared_genes),
                    "accuracy": accuracy_score(y_test, y_pred),
                    "f1": f1_score(y_test, y_pred),
                    "roc_auc": roc_auc_score(y_test, y_score),
                }
            )

    transfer_df = pd.DataFrame(transfer_results)
    viz.save_table("12_transfer/pairwise_results", transfer_df.sort_values(["train_dataset", "test_dataset"]))

    return transfer_df


def _summarize_transfers(transfer_df):
    best_transfers = transfer_df.query("train_dataset != test_dataset").sort_values(
        "roc_auc", ascending=False
    )

    viz.save_table("12_transfer/best_10_transfers", best_transfers.head(10))

    worst_transfers = transfer_df.query("train_dataset != test_dataset").sort_values("roc_auc")

    viz.save_table("12_transfer/worst_10_transfers", worst_transfers.head(10))

    transfer_df["category"] = transfer_df.apply(
        lambda r: transfer_category(r["train_dataset"], r["test_dataset"]), axis=1
    )

    for metric in ["accuracy", "f1", "roc_auc"]:
        within_mean = transfer_df.loc[transfer_df["category"] == "Within Dataset", metric].mean()

        summary = transfer_df.groupby("category")[metric].agg(["mean", "std", "count"])
        summary["drop_from_within"] = within_mean - summary["mean"]

        viz.save_table(
            f"12_transfer/by_category_{metric}", summary.sort_values("mean", ascending=False).reset_index()
        )

    source_ranking = (
        transfer_df.query("train_dataset != test_dataset")
        .groupby("train_dataset")
        .agg(
            accuracy=("accuracy", "mean"),
            f1=("f1", "mean"),
            roc_auc=("roc_auc", "mean"),
            n=("roc_auc", "count"),
        )
        .sort_values(["f1", "accuracy"], ascending=False)
    )

    viz.save_table("12_transfer/source_ranking", source_ranking.reset_index())

    target_ranking = (
        transfer_df.query("train_dataset != test_dataset")
        .groupby("test_dataset")
        .agg(
            accuracy=("accuracy", "mean"),
            f1=("f1", "mean"),
            roc_auc=("roc_auc", "mean"),
            n=("roc_auc", "count"),
        )
        .sort_values(["f1", "accuracy"])
    )

    viz.save_table("12_transfer/target_ranking", target_ranking.reset_index())

    for metric in ["roc_auc", "f1", "accuracy"]:
        directionality = []

        for ds1 in DATASET_ORDER:
            for ds2 in DATASET_ORDER:
                if ds1 >= ds2:
                    continue

                row1 = transfer_df[
                    (transfer_df["train_dataset"] == ds1) & (transfer_df["test_dataset"] == ds2)
                ]
                row2 = transfer_df[
                    (transfer_df["train_dataset"] == ds2) & (transfer_df["test_dataset"] == ds1)
                ]

                if len(row1) == 0 or len(row2) == 0:
                    continue

                score12 = row1.iloc[0][metric]
                score21 = row2.iloc[0][metric]

                directionality.append(
                    {
                        "dataset_1": ds1,
                        "dataset_2": ds2,
                        f"{metric}_1_to_2": score12,
                        f"{metric}_2_to_1": score21,
                        "difference": score12 - score21,
                    }
                )

        directionality_df = pd.DataFrame(directionality)

        viz.save_table(
            f"12_transfer/directionality_{metric}",
            directionality_df.sort_values("difference", key=np.abs, ascending=False),
        )


def _test_transfer_differences(transfer_df):
    overall_tests = []
    pairwise_tests = []
    for metric in ["accuracy", "f1", "roc_auc"]:
        groups = []

        for category in transfer_df["category"].unique():
            values = transfer_df.loc[transfer_df["category"] == category, metric].dropna()
            groups.append(values)

        H, p = kruskal(*groups)

        overall_tests.append({"metric": metric, "H": H, "p_value": p})

        categories = sorted(transfer_df["category"].unique())

        for c1, c2 in combinations(categories, 2):
            x = transfer_df.loc[transfer_df["category"] == c1, metric].dropna()
            y = transfer_df.loc[transfer_df["category"] == c2, metric].dropna()

            stat, p = mannwhitneyu(x, y, alternative="two-sided")

            pairwise_tests.append(
                {"metric": metric, "category_1": c1, "category_2": c2, "U": stat, "p_value": p}
            )

    viz.save_table("12_transfer/kruskal_wallis", pd.DataFrame(overall_tests))
    viz.save_table("12_transfer/pairwise_mann_whitney", pd.DataFrame(pairwise_tests))


def _analyze_shared_genes(transfer_df):
    metrics = {"accuracy": "Accuracy", "f1": "F1 Score", "roc_auc": "ROC-AUC"}

    correlations = []
    for metric, label in metrics.items():
        pearson_r = transfer_df[["shared_genes", metric]].corr().iloc[0, 1]
        spearman_r, spearman_p = spearmanr(transfer_df["shared_genes"], transfer_df[metric])

        viz.plot_shared_genes(transfer_df, metric, label, pearson_r, spearman_r)

        correlations.append(
            {"metric": metric, "pearson_r": pearson_r, "spearman_r": spearman_r, "spearman_p": spearman_p}
        )

    viz.save_table("12_transfer/shared_gene_correlations", pd.DataFrame(correlations))


def run_transfer(classification):
    """Select the transfer model and evaluate every source and target pair."""
    transfer_model = _select_transfer_model(
        classification.supervised_results_df, classification.best_supervised_searches
    )
    transfer_df = _evaluate_pairs(
        classification.supervised_data, classification.best_supervised_searches, transfer_model
    )

    viz.plot_transfer_heatmaps(transfer_df)

    _summarize_transfers(transfer_df)

    viz.plot_transfer_by_category(transfer_df)

    _test_transfer_differences(transfer_df)

    _analyze_shared_genes(transfer_df)

    return transfer_df, transfer_model


def _train_multi_dataset_models(supervised_data, transfer_df):
    multi_vs_single_results = []

    for held_out in DATASET_ORDER:
        print(f"\nHeld-out test dataset: {held_out}")

        X_test, y_test = supervised_data[held_out]

        train_datasets = [d for d in DATASET_ORDER if d != held_out]

        train_gene_union = sorted(set().union(*[set(supervised_data[d][0].columns) for d in train_datasets]))

        shared_genes = sorted(set(train_gene_union) & set(X_test.columns))

        print(f"Shared genes for multi-dataset model: {len(shared_genes)}")

        X_train_multi_list = []
        y_train_multi_list = []

        for d in train_datasets:
            X_d, y_d = supervised_data[d]

            X_d_aligned = X_d.reindex(columns=shared_genes, fill_value=0)

            X_train_multi_list.append(X_d_aligned)
            y_train_multi_list.append(y_d)

        X_train_multi = pd.concat(X_train_multi_list, axis=0)
        y_train_multi = np.concatenate(y_train_multi_list)
        X_test_aligned = X_test.reindex(columns=shared_genes, fill_value=0)

        multi_model = LogisticRegression(max_iter=5000, class_weight="balanced", random_state=42)

        multi_model.fit(X_train_multi, y_train_multi)

        multi_pred = multi_model.predict(X_test_aligned)
        multi_prob = multi_model.predict_proba(X_test_aligned)[:, 1]

        multi_auc = roc_auc_score(y_test, multi_prob)
        multi_acc = accuracy_score(y_test, multi_pred)
        multi_f1 = f1_score(y_test, multi_pred)

        single_candidates = transfer_df.query("test_dataset == @held_out and train_dataset != @held_out")

        best_auc_row = single_candidates.sort_values("roc_auc", ascending=False).iloc[0]
        best_accuracy_row = single_candidates.sort_values("accuracy", ascending=False).iloc[0]
        best_f1_row = single_candidates.sort_values("f1", ascending=False).iloc[0]

        print(
            f"Best single-dataset source by ROC-AUC: "
            f"{best_auc_row['train_dataset']} "
            f"(AUC={best_auc_row['roc_auc']:.3f})"
        )
        print(
            f"Best single-dataset source by Accuracy: "
            f"{best_accuracy_row['train_dataset']} "
            f"(Accuracy={best_accuracy_row['accuracy']:.3f})"
        )
        print(
            f"Best single-dataset source by F1: "
            f"{best_f1_row['train_dataset']} "
            f"(F1={best_f1_row['f1']:.3f})"
        )

        print(f"Multi-dataset AUC: {multi_auc:.3f}")
        print(f"Multi-dataset Accuracy: {multi_acc:.3f}")
        print(f"Multi-dataset F1: {multi_f1:.3f}")

        multi_vs_single_results.append(
            {
                "held_out_dataset": held_out,
                "multi_train_datasets": " + ".join(train_datasets),
                "n_shared_genes": len(shared_genes),
                "multi_dataset_auc": multi_auc,
                "best_single_auc": best_auc_row["roc_auc"],
                "best_single_auc_train_dataset": best_auc_row["train_dataset"],
                "auc_improvement": multi_auc - best_auc_row["roc_auc"],
                "multi_dataset_accuracy": multi_acc,
                "best_single_accuracy": best_accuracy_row["accuracy"],
                "best_single_accuracy_train_dataset": best_accuracy_row["train_dataset"],
                "accuracy_improvement": multi_acc - best_accuracy_row["accuracy"],
                "multi_dataset_f1": multi_f1,
                "best_single_f1": best_f1_row["f1"],
                "best_single_f1_train_dataset": best_f1_row["train_dataset"],
                "f1_improvement": multi_f1 - best_f1_row["f1"],
            }
        )

    return pd.DataFrame(multi_vs_single_results)


def compare_multi_vs_single(classification, transfer_df):
    """Compare training on three datasets with the best single source for each metric."""
    multi_vs_single_df = _train_multi_dataset_models(classification.supervised_data, transfer_df)

    auc_multi_vs_single_df = multi_vs_single_df[
        [
            "held_out_dataset",
            "best_single_auc_train_dataset",
            "multi_train_datasets",
            "n_shared_genes",
            "multi_dataset_auc",
            "best_single_auc",
            "auc_improvement",
        ]
    ].sort_values("auc_improvement", ascending=False)

    viz.save_table("14_multi_dataset/multi_vs_single_roc_auc", auc_multi_vs_single_df)

    accuracy_multi_vs_single_df = multi_vs_single_df[
        [
            "held_out_dataset",
            "best_single_accuracy_train_dataset",
            "multi_train_datasets",
            "n_shared_genes",
            "multi_dataset_accuracy",
            "best_single_accuracy",
            "accuracy_improvement",
        ]
    ].sort_values("accuracy_improvement", ascending=False)

    viz.save_table("14_multi_dataset/multi_vs_single_accuracy", accuracy_multi_vs_single_df)

    f1_multi_vs_single_df = multi_vs_single_df[
        [
            "held_out_dataset",
            "best_single_f1_train_dataset",
            "multi_train_datasets",
            "n_shared_genes",
            "multi_dataset_f1",
            "best_single_f1",
            "f1_improvement",
        ]
    ].sort_values("f1_improvement", ascending=False)

    viz.save_table("14_multi_dataset/multi_vs_single_f1", f1_multi_vs_single_df)

    viz.plot_multi_vs_single(multi_vs_single_df)

    summary_multi_vs_single = pd.DataFrame(
        {
            "metric": ["Accuracy", "F1", "ROC-AUC"],
            "multi_dataset": [
                multi_vs_single_df["multi_dataset_accuracy"].mean(),
                multi_vs_single_df["multi_dataset_f1"].mean(),
                multi_vs_single_df["multi_dataset_auc"].mean(),
            ],
            "best_single_dataset": [
                multi_vs_single_df["best_single_accuracy"].mean(),
                multi_vs_single_df["best_single_f1"].mean(),
                multi_vs_single_df["best_single_auc"].mean(),
            ],
        }
    )

    summary_multi_vs_single["improvement"] = (
        summary_multi_vs_single["multi_dataset"] - summary_multi_vs_single["best_single_dataset"]
    )

    viz.save_table("14_multi_dataset/average_improvement", summary_multi_vs_single)

    viz.plot_transfer_networks(transfer_df)

    return multi_vs_single_df, summary_multi_vs_single

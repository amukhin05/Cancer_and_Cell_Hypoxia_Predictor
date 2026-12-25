"""Within-dataset and joined supervised classifiers (notebook sections 11 and 15)."""

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

from . import visualization as viz
from .config import (
    DATASET_ORDER,
    DATASET_TITLES,
    N_JOBS,
    SUPERVISED_RANDOM_STATE,
    SUPERVISED_RUN_MODE,
)


@dataclass
class ClassificationResults:
    supervised_data: dict
    supervised_results_df: pd.DataFrame
    best_supervised_searches: dict
    best_model_lookup: dict
    model_specs: dict
    scoring: dict
    cv_prediction_summary_df: pd.DataFrame


@dataclass
class JoinedClassifier:
    best_joined_model_name: str
    final_hypoxia_model: Pipeline
    shared_all_genes: list[str]
    joined_model_results_df: pd.DataFrame
    cell_line_generalization_df: pd.DataFrame
    technology_generalization_df: pd.DataFrame
    ci_result: dict


TARGET_MAP = {
    "Normoxia": 0,
    "Norm": 0,
    "Normo": 0,
    "Hypoxia": 1,
    "Hypo": 1,
}

SCORING = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "f1": "f1",
    "roc_auc": "roc_auc",
}


JOINED_MODEL_SELECTION_MAX_CELLS = 8000


def prepare_supervised_data(dr_tables, dr_meta):
    supervised_data = {}

    for dataset_name in DATASET_ORDER:
        X = dr_tables[dataset_name].copy()

        meta = dr_meta[dataset_name].copy()

        if "condition" in meta.columns:
            y_raw = meta["condition"]
        elif "Condition" in meta.columns:
            y_raw = meta["Condition"]
        else:
            raise ValueError(f"{dataset_name}: could not find condition column in dr_meta.")

        y = y_raw.map(TARGET_MAP)

        if y.isna().any():
            bad_values = sorted(y_raw[y.isna()].unique())
            raise ValueError(f"{dataset_name}: unknown labels found: {bad_values}")

        y = y.astype(int)

        assert X.index.equals(y.index), f"{dataset_name}: X and y indexes are not aligned."
        assert X.shape[0] == len(y), f"{dataset_name}: number of cells mismatch."
        assert X.shape[1] == 3000, f"{dataset_name}: expected 3000 genes/features."

        supervised_data[dataset_name] = (X, y)

    print("Supervised datasets:")
    for dataset_name, (X, y) in supervised_data.items():
        label_counts = y.value_counts().rename(index={0: "Normoxia", 1: "Hypoxia"}).to_dict()
        print(f"{dataset_name:<18} {X.shape[0]:>6} cells x {X.shape[1]:>4} genes | {label_counts}")

    return supervised_data


def make_cv(n_cells, run_mode=SUPERVISED_RUN_MODE):
    if run_mode != "fast" and n_cells < 500:
        return RepeatedStratifiedKFold(
            n_splits=5,
            n_repeats=3,
            random_state=SUPERVISED_RANDOM_STATE,
        )
    return StratifiedKFold(
        n_splits=3 if run_mode == "fast" and n_cells >= 500 else 5,
        shuffle=True,
        random_state=SUPERVISED_RANDOM_STATE,
    )


def build_model_specs():
    if SUPERVISED_RUN_MODE == "fast":
        K_GRID_SMALL = [100, 500, "all"]
        K_GRID_TREE = [500, "all"]
        PCA_GRID = [25, 50]
    else:
        K_GRID_SMALL = [100, 250, 500, 1000, "all"]
        K_GRID_TREE = [250, 500, 1000, "all"]
        PCA_GRID = [10, 25, 50, 100]

    model_specs = {
        "Logistic_L2_ANOVA": {
            "pipeline": Pipeline(
                [
                    ("scale", StandardScaler()),
                    ("select", SelectKBest(score_func=f_classif)),
                    (
                        "clf",
                        LogisticRegression(
                            penalty="l2",
                            solver="saga",
                            class_weight="balanced",
                            max_iter=5000,
                            random_state=SUPERVISED_RANDOM_STATE,
                            n_jobs=N_JOBS,
                        ),
                    ),
                ]
            ),
            "param_grid": {
                "select__k": K_GRID_SMALL,
                "clf__C": [0.1, 1, 10],
            },
            "run_on_dropseq": True,
        },
        "LinearSVM_ANOVA": {
            "pipeline": Pipeline(
                [
                    ("scale", StandardScaler()),
                    ("select", SelectKBest(score_func=f_classif)),
                    (
                        "clf",
                        LinearSVC(
                            class_weight="balanced",
                            max_iter=10000,
                            random_state=SUPERVISED_RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            "param_grid": {
                "select__k": K_GRID_SMALL,
                "clf__C": [0.01, 0.1, 1, 10],
            },
            "run_on_dropseq": True,
        },
        "RBF_SVM_ANOVA": {
            "pipeline": Pipeline(
                [
                    ("scale", StandardScaler()),
                    ("select", SelectKBest(score_func=f_classif)),
                    (
                        "clf",
                        SVC(
                            kernel="rbf",
                            class_weight="balanced",
                            probability=False,
                            random_state=SUPERVISED_RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            "param_grid": {
                "select__k": [100, 250, 500] if SUPERVISED_RUN_MODE == "full" else [100, 500],
                "clf__C": [0.1, 1, 10],
                "clf__gamma": ["scale"],
            },
            "run_on_dropseq": False,
        },
        "RandomForest_ANOVA": {
            "pipeline": Pipeline(
                [
                    ("select", SelectKBest(score_func=f_classif)),
                    (
                        "clf",
                        RandomForestClassifier(
                            n_estimators=300 if SUPERVISED_RUN_MODE == "full" else 150,
                            class_weight="balanced_subsample",
                            random_state=SUPERVISED_RANDOM_STATE,
                            n_jobs=N_JOBS,
                        ),
                    ),
                ]
            ),
            "param_grid": {
                "select__k": K_GRID_TREE,
                "clf__max_features": ["sqrt", "log2"],
                "clf__max_depth": [None, 10, 20],
            },
            "run_on_dropseq": True,
        },
        "ExtraTrees_ANOVA": {
            "pipeline": Pipeline(
                [
                    ("select", SelectKBest(score_func=f_classif)),
                    (
                        "clf",
                        ExtraTreesClassifier(
                            n_estimators=300 if SUPERVISED_RUN_MODE == "full" else 150,
                            class_weight="balanced",
                            random_state=SUPERVISED_RANDOM_STATE,
                            n_jobs=N_JOBS,
                        ),
                    ),
                ]
            ),
            "param_grid": {
                "select__k": K_GRID_TREE,
                "clf__max_features": ["sqrt", "log2"],
                "clf__max_depth": [None, 10, 20],
            },
            "run_on_dropseq": True,
        },
        "PCA_Logistic": {
            "pipeline": Pipeline(
                [
                    ("scale", StandardScaler()),
                    ("pca", PCA(random_state=SUPERVISED_RANDOM_STATE)),
                    (
                        "clf",
                        LogisticRegression(
                            penalty="l2",
                            solver="saga",
                            class_weight="balanced",
                            max_iter=5000,
                            random_state=SUPERVISED_RANDOM_STATE,
                            n_jobs=N_JOBS,
                        ),
                    ),
                ]
            ),
            "param_grid": {
                "pca__n_components": PCA_GRID,
                "clf__C": [0.1, 1, 10],
            },
            "run_on_dropseq": True,
        },
        "PCA_LinearSVM": {
            "pipeline": Pipeline(
                [
                    ("scale", StandardScaler()),
                    ("pca", PCA(random_state=SUPERVISED_RANDOM_STATE)),
                    (
                        "clf",
                        LinearSVC(
                            class_weight="balanced",
                            max_iter=10000,
                            random_state=SUPERVISED_RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            "param_grid": {
                "pca__n_components": PCA_GRID,
                "clf__C": [0.01, 0.1, 1, 10],
            },
            "run_on_dropseq": True,
        },
        "GaussianNB_ANOVA": {
            "pipeline": Pipeline(
                [
                    ("select", SelectKBest(score_func=f_classif)),
                    ("clf", GaussianNB()),
                ]
            ),
            "param_grid": {
                "select__k": K_GRID_SMALL,
            },
            "run_on_dropseq": True,
        },
        "KNN_PCA": {
            "pipeline": Pipeline(
                [
                    ("scale", StandardScaler()),
                    ("pca", PCA(random_state=SUPERVISED_RANDOM_STATE)),
                    ("clf", KNeighborsClassifier()),
                ]
            ),
            "param_grid": {
                "pca__n_components": PCA_GRID,
                "clf__n_neighbors": [3, 5, 11],
                "clf__weights": ["uniform", "distance"],
            },
            "run_on_dropseq": False,
        },
    }

    return model_specs


def stratified_subsample(X, y, max_cells=4000, random_state=SUPERVISED_RANDOM_STATE):
    if len(y) <= max_cells:
        return X, y

    rng = np.random.default_rng(random_state)
    selected_indices = []

    for label in sorted(y.unique()):
        label_indices = np.where(y.values == label)[0]
        n_label = len(label_indices)
        n_select = int(round(max_cells * n_label / len(y)))
        n_select = min(n_select, n_label)

        chosen = rng.choice(label_indices, size=n_select, replace=False)
        selected_indices.extend(chosen)

    selected_indices = np.array(selected_indices)
    rng.shuffle(selected_indices)

    return X.iloc[selected_indices].copy(), y.iloc[selected_indices].copy()


def fit_candidate(model_name, spec, X, y, cv, scoring, dataset_name=None):
    """Run the notebook's ROC-AUC search and retain failed runs for reporting."""
    model_start = time.perf_counter()
    row = {}
    if dataset_name is not None:
        row["dataset"] = dataset_name
        row["dataset_title"] = DATASET_TITLES.get(dataset_name, dataset_name)
    row["model"] = model_name

    search = GridSearchCV(
        estimator=spec["pipeline"] if dataset_name is not None else clone(spec["pipeline"]),
        param_grid=spec["param_grid"],
        scoring=scoring,
        refit="roc_auc",
        cv=cv,
        n_jobs=N_JOBS,
        return_train_score=False,
        error_score=np.nan,
        verbose=1,
    )

    try:
        search.fit(X, y)
        best_idx = search.best_index_
        row["best_params"] = search.best_params_
        for metric in ("accuracy", "balanced_accuracy", "f1", "roc_auc"):
            for stat in ("mean", "std"):
                row[f"{stat}_{metric}"] = search.cv_results_[f"{stat}_test_{metric}"][best_idx]
        if dataset_name is not None:
            row["mean_fit_time"] = search.cv_results_["mean_fit_time"][best_idx]
        row["run_time_seconds"] = time.perf_counter() - model_start
        row["status"] = "OK"
        print(f"Finished {model_name}: ROC-AUC = " f"{row['mean_roc_auc']:.4f} +/- {row['std_roc_auc']:.4f}")
        print(f"Best params: {search.best_params_}")
    except Exception as exc:
        search = None
        row["best_params"] = None
        for metric in ("accuracy", "balanced_accuracy", "f1", "roc_auc"):
            row[f"mean_{metric}"] = np.nan
            row[f"std_{metric}"] = np.nan
        if dataset_name is not None:
            row["mean_fit_time"] = np.nan
        row["run_time_seconds"] = time.perf_counter() - model_start
        row["status"] = f"FAILED: {type(exc).__name__}: {exc}"
        print(f"FAILED {model_name}: {exc}")

    return row, search


def run_supervised_benchmark_for_dataset(
    dataset_name,
    supervised_data,
    model_specs_to_run,
    supervised_results,
    best_supervised_searches,
    skip_existing=True,
):
    X_full, y_full = supervised_data[dataset_name]

    is_dropseq = "DropSeq" in dataset_name or "drop" in dataset_name.lower()

    if is_dropseq:
        X, y = stratified_subsample(X_full, y_full, max_cells=4000)
        print(f"Using stratified DropSeq subsample: {X.shape[0]} cells out of {X_full.shape[0]}")
    else:
        X, y = X_full, y_full
    cv = make_cv(len(y_full))

    already_done = {(row["dataset"], row["model"]) for row in supervised_results if row.get("status") == "OK"}

    print("\n" + "=" * 80)
    print(f"Dataset: {dataset_name}")
    print(f"Shape: {X.shape[0]} cells x {X.shape[1]} genes")
    print(f"Class counts: {y.value_counts().rename(index={0: 'Normoxia', 1: 'Hypoxia'}).to_dict()}")
    print("=" * 80)

    for model_name, spec in model_specs_to_run.items():

        if skip_existing and (dataset_name, model_name) in already_done:
            print(f"Skipping {model_name}: already completed.")
            continue

        if is_dropseq and not spec.get("run_on_dropseq", True):
            print(f"Skipping {model_name}: marked too expensive for DropSeq.")
            continue

        print(f"\nRunning {model_name}...")
        result_row, search = fit_candidate(model_name, spec, X, y, cv, SCORING, dataset_name)
        if search is not None:
            best_supervised_searches[(dataset_name, model_name)] = search
        supervised_results.append(result_row)

        partial_df = pd.DataFrame(supervised_results)
        viz.save_table(
            f"11_classification/benchmarks/{dataset_name}",
            partial_df.query("dataset == @dataset_name").sort_values("mean_roc_auc", ascending=False)[
                [
                    "dataset",
                    "model",
                    "mean_roc_auc",
                    "std_roc_auc",
                    "mean_f1",
                    "mean_balanced_accuracy",
                    "status",
                ]
            ],
        )

    print(f"\nCompleted benchmark for {dataset_name}.")


def summarize_benchmarks(supervised_results_df):
    display_cols = [
        "dataset",
        "model",
        "mean_roc_auc",
        "std_roc_auc",
        "mean_f1",
        "std_f1",
        "mean_balanced_accuracy",
        "std_balanced_accuracy",
        "mean_accuracy",
        "std_accuracy",
        "best_params",
        "run_time_seconds",
        "status",
    ]

    viz.save_table(
        "11_classification/all_benchmarks",
        supervised_results_df[display_cols].sort_values(["dataset", "mean_roc_auc"], ascending=[True, False]),
    )

    valid_results = supervised_results_df.query("status == 'OK'").copy()

    best_models_by_dataset = (
        valid_results.sort_values(["dataset", "mean_roc_auc"], ascending=[True, False])
        .groupby("dataset", as_index=False)
        .head(1)
        .reset_index(drop=True)
    )

    viz.save_table(
        "11_classification/best_models",
        best_models_by_dataset[
            [
                "dataset",
                "model",
                "mean_roc_auc",
                "std_roc_auc",
                "mean_f1",
                "mean_balanced_accuracy",
                "mean_accuracy",
                "best_params",
            ]
        ],
    )

    best_model_lookup = {row["dataset"]: row["model"] for _, row in best_models_by_dataset.iterrows()}

    viz.plot_model_comparison(valid_results)

    return best_model_lookup


def evaluate_best_models(supervised_data, best_model_lookup, best_supervised_searches):
    cv_prediction_rows = []
    confusion_matrices = {}

    for dataset_name in DATASET_ORDER:
        X, y = supervised_data[dataset_name]
        cv = make_cv(len(y))
        model_name = best_model_lookup[dataset_name]
        estimator = clone(best_supervised_searches[(dataset_name, model_name)].best_estimator_)

        y_pred = cross_val_predict(
            estimator,
            X,
            y,
            cv=cv,
            n_jobs=N_JOBS,
            method="predict",
        )

        cm = confusion_matrix(y, y_pred, labels=[0, 1])

        confusion_matrices[dataset_name] = cm

        cv_prediction_rows.append(
            {
                "dataset": dataset_name,
                "model": model_name,
                "accuracy": accuracy_score(y, y_pred),
                "balanced_accuracy": balanced_accuracy_score(y, y_pred),
                "f1": f1_score(y, y_pred),
                "n_normoxia": int((y == 0).sum()),
                "n_hypoxia": int((y == 1).sum()),
                "tn": int(cm[0, 0]),
                "fp": int(cm[0, 1]),
                "fn": int(cm[1, 0]),
                "tp": int(cm[1, 1]),
            }
        )

    viz.plot_confusion_matrices(confusion_matrices, best_model_lookup)

    cv_prediction_summary_df = pd.DataFrame(cv_prediction_rows)

    viz.save_table("11_classification/cross_validation_metrics", cv_prediction_summary_df)

    return cv_prediction_summary_df


def run_classification(dr):
    """Run the section 11 benchmarks and compare the winning models on full datasets."""
    supervised_data = prepare_supervised_data(dr.dr_tables, dr.dr_meta)
    model_specs = build_model_specs()
    supervised_results = []
    best_supervised_searches = {}

    dropseq_model_specs = {
        key: model_specs[key]
        for key in [
            "Logistic_L2_ANOVA",
            "LinearSVM_ANOVA",
            "RandomForest_ANOVA",
            "PCA_Logistic",
            "GaussianNB_ANOVA",
        ]
        if key in model_specs
    }

    for dataset_name in DATASET_ORDER:
        specs = dropseq_model_specs if "DropSeq" in dataset_name else model_specs
        run_supervised_benchmark_for_dataset(
            dataset_name, supervised_data, specs, supervised_results, best_supervised_searches
        )

    supervised_results_df = pd.DataFrame(supervised_results)
    best_model_lookup = summarize_benchmarks(supervised_results_df)
    cv_prediction_summary_df = evaluate_best_models(
        supervised_data, best_model_lookup, best_supervised_searches
    )

    return ClassificationResults(
        supervised_data,
        supervised_results_df,
        best_supervised_searches,
        best_model_lookup,
        model_specs,
        SCORING,
        cv_prediction_summary_df,
    )


def prepare_joined_training_data(supervised_data):
    shared_all_genes = sorted(set.intersection(*[set(supervised_data[d][0].columns) for d in DATASET_ORDER]))

    print(f"Genes shared by all datasets: {len(shared_all_genes)}")

    if len(shared_all_genes) < 50:
        print("WARNING: Very few shared genes. Model may be unstable.")

    X_final_list = []
    y_final_list = []

    for dataset_name in DATASET_ORDER:
        X_d, y_d = supervised_data[dataset_name]

        X_d_aligned = X_d.reindex(
            columns=shared_all_genes,
            fill_value=0,
        )

        X_final_list.append(X_d_aligned)
        y_final_list.append(y_d)

    X_final = pd.concat(X_final_list, axis=0)
    y_final = np.concatenate(y_final_list)

    print("Final joined training matrix:", X_final.shape)
    print("Final joined label vector:", y_final.shape)
    print("Source datasets:", ", ".join(DATASET_ORDER))

    return X_final, y_final, shared_all_genes


def select_joined_model(X_final, y_final, model_specs, scoring):
    joined_model_results = []
    joined_model_searches = {}

    if X_final.shape[0] > JOINED_MODEL_SELECTION_MAX_CELLS:
        X_joined_search, y_joined_search = stratified_subsample(
            X_final,
            pd.Series(y_final, index=X_final.index),
            max_cells=JOINED_MODEL_SELECTION_MAX_CELLS,
            random_state=SUPERVISED_RANDOM_STATE,
        )
        y_joined_search = np.asarray(y_joined_search)
        print(
            f"Joined model selection uses a stratified subset: "
            f"{X_joined_search.shape[0]} of {X_final.shape[0]} cells"
        )
    else:
        X_joined_search = X_final
        y_joined_search = y_final
        print("Joined model selection uses all joined training cells.")

    if X_joined_search.shape[0] < 500:
        joined_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SUPERVISED_RANDOM_STATE)
    else:
        joined_cv = StratifiedKFold(
            n_splits=3 if SUPERVISED_RUN_MODE == "fast" else 5,
            shuffle=True,
            random_state=SUPERVISED_RANDOM_STATE,
        )

    for model_name, spec in model_specs.items():
        print(f"\nRunning joined-dataset search for {model_name}...")
        row, search = fit_candidate(model_name, spec, X_joined_search, y_joined_search, joined_cv, scoring)
        if search is not None:
            joined_model_searches[model_name] = search
        joined_model_results.append(row)

    joined_model_results_df = pd.DataFrame(joined_model_results)

    viz.save_table(
        "15_joined_classifier/model_selection",
        joined_model_results_df.sort_values("mean_roc_auc", ascending=False),
    )

    valid_joined_results = joined_model_results_df.query("status == 'OK'").copy()

    if valid_joined_results.empty:
        raise ValueError("No joined-dataset model search completed successfully.")

    best_joined_row = valid_joined_results.sort_values(
        ["mean_roc_auc", "mean_f1", "mean_balanced_accuracy"], ascending=False
    ).iloc[0]

    best_joined_model_name = best_joined_row["model"]

    print("Best joined-dataset model:", best_joined_model_name)
    print("Best joined-dataset CV ROC-AUC:", round(best_joined_row["mean_roc_auc"], 4))
    print("Best joined-dataset parameters:", best_joined_row["best_params"])

    final_hypoxia_model = clone(joined_model_searches[best_joined_model_name].best_estimator_)
    final_hypoxia_model.fit(X_final, y_final)

    print("Final joined multi-dataset hypoxia model trained on all available training cells.")
    print(f"Model type: {best_joined_model_name}")
    print(f"Training datasets: {', '.join(DATASET_ORDER)}")
    print(f"Training samples: {X_final.shape[0]}")
    print(f"Training genes: {X_final.shape[1]}")

    return best_joined_model_name, final_hypoxia_model, joined_model_results_df


def compute_extended_metrics(y_true, y_pred, y_score):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_score),
    }


def infer_cell_line(dataset_name):
    if "MCF7" in dataset_name:
        return "MCF7"
    elif "HCC1806" in dataset_name:
        return "HCC1806"
    else:
        return "Unknown"


def get_model_scores(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    raise AttributeError("Model has neither predict_proba nor decision_function.")


def infer_technology(dataset_name):
    if "SmartSeq" in dataset_name:
        return "SmartSeq"
    elif "DropSeq" in dataset_name:
        return "DropSeq"
    else:
        return "Unknown"


def evaluate_holdout(supervised_data, final_hypoxia_model, best_joined_model_name, infer_group):
    """Leave out each cell line or technology in sorted order (sections 15.1–15.2)."""
    rows = []
    by_cell_line = infer_group is infer_cell_line
    group_column = "held_out_cell_line" if by_cell_line else "held_out_technology"

    for held_out in sorted(set(infer_group(d) for d in DATASET_ORDER)):
        train_datasets = [d for d in DATASET_ORDER if infer_group(d) != held_out]
        test_datasets = [d for d in DATASET_ORDER if infer_group(d) == held_out]

        shared_genes = sorted(
            set.intersection(*[set(supervised_data[d][0].columns) for d in train_datasets + test_datasets])
        )

        X_train = pd.concat(
            [supervised_data[d][0].reindex(columns=shared_genes, fill_value=0) for d in train_datasets]
        )
        y_train = np.concatenate([supervised_data[d][1] for d in train_datasets])
        X_test = pd.concat(
            [supervised_data[d][0].reindex(columns=shared_genes, fill_value=0) for d in test_datasets]
        )
        y_test = np.concatenate([supervised_data[d][1] for d in test_datasets])

        model = clone(final_hypoxia_model)
        model.fit(X_train, y_train)
        if by_cell_line:
            y_score = get_model_scores(model, X_test)
        else:
            y_score = model.predict_proba(X_test)[:, 1]
        y_pred = model.predict(X_test)

        metrics = compute_extended_metrics(y_test, y_pred, y_score)
        metrics[group_column] = held_out
        metrics["train_datasets"] = " + ".join(train_datasets)
        metrics["test_datasets"] = " + ".join(test_datasets)
        if by_cell_line:
            metrics["model"] = best_joined_model_name
        metrics["n_genes"] = len(shared_genes)
        rows.append(metrics)

    results_df = pd.DataFrame(rows)
    viz.save_table(f"15_joined_classifier/{group_column}", results_df)
    return results_df, y_test, y_score


def bootstrap_auc_ci(y_true, y_score, n_bootstraps=1000, random_state=42):
    rng = np.random.default_rng(random_state)
    aucs = []

    y_true = np.array(y_true)
    y_score = np.array(y_score)

    for _ in range(n_bootstraps):
        indices = rng.choice(np.arange(len(y_true)), size=len(y_true), replace=True)

        if len(np.unique(y_true[indices])) < 2:
            continue

        aucs.append(roc_auc_score(y_true[indices], y_score[indices]))

    return {
        "auc_mean": np.mean(aucs),
        "auc_ci_lower": np.percentile(aucs, 2.5),
        "auc_ci_upper": np.percentile(aucs, 97.5),
    }


def train_joined_classifier(classification, transfer_model):
    """Select the joined classifier, refit on all training cells, and evaluate held-out groups."""
    print(f"Transfer-selected model type from earlier sections: {transfer_model}")
    supervised_data = classification.supervised_data
    X_final, y_final, shared_all_genes = prepare_joined_training_data(supervised_data)
    best_joined_model_name, final_hypoxia_model, joined_model_results_df = select_joined_model(
        X_final, y_final, classification.model_specs, classification.scoring
    )
    cell_line_generalization_df, _, _ = evaluate_holdout(
        supervised_data, final_hypoxia_model, best_joined_model_name, infer_cell_line
    )
    technology_generalization_df, y_test, y_score = evaluate_holdout(
        supervised_data, final_hypoxia_model, best_joined_model_name, infer_technology
    )

    # Cell 287 bootstraps the predictions from the last held-out technology.
    ci_result = bootstrap_auc_ci(y_test, y_score, n_bootstraps=1000)
    viz.save_table("15_joined_classifier/bootstrap_auc_interval", pd.DataFrame([ci_result]))
    return JoinedClassifier(
        best_joined_model_name,
        final_hypoxia_model,
        shared_all_genes,
        joined_model_results_df,
        cell_line_generalization_df,
        technology_generalization_df,
        ci_result,
    )

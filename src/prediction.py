"""Apply the within-dataset winners and joined classifier to all test matrices (Section 16)."""

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

from . import visualization as viz
from .config import DATASET_ORDER, PROJECT_ROOT
from .data_loading import TEST_FILES, load_expression


def load_test_expression_as_cells_by_genes(file_path):
    df_genes_by_cells = load_expression(file_path)
    return df_genes_by_cells.T


def get_hypoxia_scores(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1], "hypoxia_probability"
    if hasattr(model, "decision_function"):
        return model.decision_function(X), "hypoxia_score"
    raise AttributeError("Model has neither predict_proba nor decision_function.")


def predict_test_matrix(model, test_file_path, required_genes, output_path, dataset_name, model_label):
    X_test_raw = load_test_expression_as_cells_by_genes(test_file_path)

    missing_genes = sorted(set(required_genes) - set(X_test_raw.columns))

    X_test = X_test_raw.reindex(columns=required_genes, fill_value=0)
    X_test = np.log2(X_test + 1)

    y_pred = model.predict(X_test)
    y_score, score_column = get_hypoxia_scores(model, X_test)

    predictions = pd.DataFrame(
        {
            "dataset": dataset_name,
            "cell_id": X_test.index.astype(str),
            "predicted_status": np.where(np.asarray(y_pred) == 1, "Hypoxia", "Normoxia"),
            score_column: y_score,
        }
    )

    output_path = viz.save_csv(predictions, output_path)
    predictions.attrs["output_path"] = output_path

    print(f"Saved {output_path} ({len(predictions)} cells)")
    if missing_genes:
        print(f"  Warning: {dataset_name} missing {len(missing_genes)} required genes; filled with zero.")

    return predictions


def run_predictions(classification, joined, output_dir=PROJECT_ROOT / "Final_Predictions"):
    supervised_data = classification.supervised_data
    best_model_lookup = classification.best_model_lookup
    best_supervised_searches = classification.best_supervised_searches
    final_hypoxia_model = joined.final_hypoxia_model
    shared_all_genes = joined.shared_all_genes
    best_joined_model_name = joined.best_joined_model_name
    output_dir.mkdir(exist_ok=True)
    print("Prediction output folder:", output_dir.resolve())
    best_classifier_prediction_files = []
    best_classifier_predictions = {}

    for dataset_name in DATASET_ORDER:
        if dataset_name not in best_model_lookup:
            raise KeyError(f"No best model recorded for {dataset_name}. Run Section 11.5 first.")

        best_model_name = best_model_lookup[dataset_name]
        search_key = (dataset_name, best_model_name)

        if search_key not in best_supervised_searches:
            raise KeyError(
                f"Missing fitted GridSearchCV object for {search_key}. "
                "Run the supervised benchmark cells before Section 17."
            )

        X_train, y_train = supervised_data[dataset_name]
        dataset_best_model = clone(best_supervised_searches[search_key].best_estimator_)
        dataset_best_model.fit(X_train, y_train)

        output_path = output_dir / f"best_classifier_{dataset_name}_test_predictions.csv"

        preds = predict_test_matrix(
            model=dataset_best_model,
            test_file_path=TEST_FILES[dataset_name],
            required_genes=list(X_train.columns),
            output_path=output_path,
            dataset_name=dataset_name,
            model_label=f"best_within_dataset_{best_model_name}",
        )

        best_classifier_predictions[dataset_name] = preds
        best_classifier_prediction_files.append(preds.attrs["output_path"])

    print("\nBest-classifier prediction CSV files:")
    for file_path in best_classifier_prediction_files:
        print("-", file_path)

    joined_classifier_prediction_files = []
    joined_classifier_predictions = {}

    joblib.dump(final_hypoxia_model, output_dir / "joined_multidataset_hypoxia_model.pkl")
    viz.save_csv(
        pd.Series(shared_all_genes, name="gene"),
        output_dir / "joined_multidataset_hypoxia_genes.csv",
    )

    for dataset_name in DATASET_ORDER:
        output_path = output_dir / f"joined_classifier_{dataset_name}_test_predictions.csv"

        preds = predict_test_matrix(
            model=final_hypoxia_model,
            test_file_path=TEST_FILES[dataset_name],
            required_genes=shared_all_genes,
            output_path=output_path,
            dataset_name=dataset_name,
            model_label=f"joined_multidataset_classifier_{best_joined_model_name}",
        )

        joined_classifier_predictions[dataset_name] = preds
        joined_classifier_prediction_files.append(preds.attrs["output_path"])

    print("\nJoined-classifier prediction CSV files:")
    for file_path in joined_classifier_prediction_files:
        print("-", file_path)

    section17_output_summary = pd.DataFrame(
        [
            {"prediction_type": "best_dataset_classifier", "dataset": dataset_name, "file": str(file_path)}
            for dataset_name, file_path in zip(DATASET_ORDER, best_classifier_prediction_files)
        ]
        + [
            {"prediction_type": "joined_classifier", "dataset": dataset_name, "file": str(file_path)}
            for dataset_name, file_path in zip(DATASET_ORDER, joined_classifier_prediction_files)
        ]
    )

    viz.save_table("16_predictions/output_summary", section17_output_summary)
    return section17_output_summary

"""Run the analysis in the execution order of the original notebook."""

from src import visualization
from src.classification import run_classification, train_joined_classifier
from src.clustering import run_clustering
from src.config import configure_analysis
from src.data_loading import load_data
from src.dimensionality import run_dimensionality
from src.evaluation import evaluate_dimensionality
from src.exploratory import run_exploratory_analysis
from src.feature_stability import run_feature_stability
from src.prediction import run_predictions
from src.preprocessing import run_quality_control
from src.transfer import compare_multi_vs_single, run_transfer


def main():
    umap = configure_analysis()
    visualization.configure_plots()

    data = load_data()
    run_quality_control(data.counts)
    run_exploratory_analysis(data)

    dr = run_dimensionality(data, umap)
    evaluate_dimensionality(dr)
    run_clustering(dr)

    classification = run_classification(dr)
    transfer_df, transfer_model = run_transfer(classification)
    run_feature_stability(classification, transfer_model)
    compare_multi_vs_single(classification, transfer_df)
    joined = train_joined_classifier(classification, transfer_model)
    return run_predictions(classification, joined)


if __name__ == "__main__":
    main()

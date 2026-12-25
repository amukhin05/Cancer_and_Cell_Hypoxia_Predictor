"""Distribution, sparsity, duplicate and class summaries (Section 5)."""

import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis

from . import visualization as viz


def _moment_row(name, X):
    vals = X.to_numpy(dtype=float)
    log_vals = np.log2(vals + 1)
    return {
        "Dataset": name,
        "Median skew before": float(np.median(skew(vals, axis=0))),
        "Median skew after": float(np.median(skew(log_vals, axis=0))),
        "Median kurtosis before": float(np.median(kurtosis(vals, axis=0, fisher=True))),
        "Median kurtosis after": float(np.median(kurtosis(log_vals, axis=0, fisher=True))),
    }


def run_exploratory_analysis(data):
    downstream_inputs = data.downstream_inputs
    labels = data.labels
    ss_mcf_unf = data.counts[("MCF7", "unfiltered")]
    ss_mcf_train = downstream_inputs["MCF7_SmartSeq"]
    # Value-distribution summary for the four downstream matrices, plus the
    # unfiltered MCF7 SmartSeq matrix as a raw-count reference.

    inputs_for_dist = {
        "MCF7_SmartSeq_unf": ss_mcf_unf,
        **{f"{name}_norm3k": matrix for name, matrix in downstream_inputs.items()},
    }

    dist_summary = []
    for name, X in inputs_for_dist.items():
        vals = X.to_numpy()
        nonzero_vals = vals[vals > 0]
        dist_summary.append(
            {
                "dataset": name,
                "genes": X.shape[0],
                "cells": X.shape[1],
                "% zero": ((vals == 0).mean() * 100).round(2),
                "mean": vals.mean().round(2),
                "nonzero mean": nonzero_vals.mean().round(2),
                "nonzero median": np.median(nonzero_vals).round(0),
                "max": vals.max().round(2),
            }
        )

    dist_summary_df = pd.DataFrame(dist_summary)
    viz.save_table("05_exploration/expression_distribution", dist_summary_df)

    # log2(x+1) per-cell distribution for 10 sampled MCF7 SmartSeq cells.
    sample = ss_mcf_train.sample(n=10, axis=1, random_state=42)

    viz.plot_cell_distributions(sample)
    moment_summary = pd.DataFrame([_moment_row(n, X) for n, X in downstream_inputs.items()])
    moment_summary["Skew reduction"] = (
        moment_summary["Median skew before"] - moment_summary["Median skew after"]
    )
    moment_summary["Kurtosis reduction"] = (
        moment_summary["Median kurtosis before"] - moment_summary["Median kurtosis after"]
    )

    moment_summary = moment_summary[
        [
            "Dataset",
            "Median skew before",
            "Median skew after",
            "Skew reduction",
            "Median kurtosis before",
            "Median kurtosis after",
            "Kurtosis reduction",
        ]
    ]

    viz.save_table("05_exploration/skewness_and_kurtosis", moment_summary)
    # Quantify zero inflation across the four downstream matrices.
    sparsity_df = pd.DataFrame(
        [
            {
                "dataset": name,
                "genes": X.shape[0],
                "cells": X.shape[1],
                "percent_zero": (X == 0).values.mean() * 100,
            }
            for name, X in downstream_inputs.items()
        ]
    )

    viz.save_table("05_exploration/sparsity", sparsity_df)

    viz.plot_sparsity(sparsity_df)
    # Count duplicate gene symbols and identical expression rows.
    dup_df = pd.DataFrame(
        [
            {
                "matrix": name,
                "n_genes": X.shape[0],
                "duplicate_symbols": int(X.index.duplicated().sum()),
                "duplicate_rows": int(X.duplicated().sum()),
            }
            for name, X in downstream_inputs.items()
        ]
    )

    viz.save_table("05_exploration/duplicate_genes", dup_df)

    # Summarise dataset size, label balance, sparsity, and library size.
    label_counts = labels.groupby(["dataset", "condition"]).size().unstack(fill_value=0)

    summary_df = pd.DataFrame(
        [
            {
                "dataset": name,
                "genes": X.shape[0],
                "cells": X.shape[1],
                "hypoxia": int(label_counts.loc[name, "Hypoxia"]),
                "normoxia": int(label_counts.loc[name, "Normoxia"]),
                "percent_zero": (X == 0).values.mean() * 100,
                "median_library_size": int(X.sum(axis=0).median()),
            }
            for name, X in downstream_inputs.items()
        ]
    )

    viz.save_table("05_exploration/dataset_summary", summary_df)
    return dist_summary_df, moment_summary, sparsity_df, dup_df, summary_df

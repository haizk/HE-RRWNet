import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from metrics import pooled_scores

SHARED, SHARED_REFERENCE = "Accuracy, shared pixels", "Accuracy of RRWNet, shared pixels"


def count_arrays(counts, method, measures):
    rows = counts[counts.Method == method]
    table = rows.pivot(index=["Model", "Image"], columns="Measure", values=["Count", "Total"])
    shape = rows.Model.nunique(), rows.Image.nunique(), len(measures)
    return [table[part][measures].to_numpy(float).reshape(shape) for part in ("Count", "Total")]


def resample(random, size, resamples):
    return np.vstack([np.ones(size), random.multinomial(size, np.full(size, 1 / size), resamples)])


def mean_scores(arrays, image_weights, model_weights):
    count, total = (np.tensordot(image_weights, array, axes=(1, 1)) for array in arrays)
    return np.einsum("rm,rms->rs", model_weights, 100 * count / total) / len(arrays[0])


def compare(counts, method, reference, resamples=10000):
    measures = list(counts.Measure.unique())
    random = np.random.default_rng(77)
    arrays, reference_arrays = (count_arrays(counts, name, measures) for name in (method, reference))
    image_weights = resample(random, arrays[0].shape[1], resamples)
    scores = mean_scores(arrays, image_weights, resample(random, len(arrays[0]), resamples))
    reference_scores = mean_scores(reference_arrays, image_weights, resample(random, len(reference_arrays[0]), resamples))
    shared, shared_reference = measures.index(SHARED), measures.index(SHARED_REFERENCE)
    reference_scores[:, shared] = scores[:, shared_reference] if reference == "RRWNet" else np.nan
    differences = scores - reference_scores
    low, high = np.percentile(differences[1:], [2.5, 97.5], axis=0)
    table = pd.DataFrame({reference: reference_scores[0], method: scores[0], "Difference": differences[0], "Low": low, "High": high}, index=measures)
    return table.drop(SHARED_REFERENCE).dropna()


def main():
    parser = argparse.ArgumentParser(description="Print the test scores and the differences with 95% intervals from a paired bootstrap.")
    parser.add_argument("--counts", type=Path, default=Path("results/counts.csv"))
    parser.add_argument("--method", default="HE-RRWNet")
    parser.add_argument("--reference", default="RRWNet")
    settings = parser.parse_args()

    for dataset, counts in pd.read_csv(settings.counts, dtype={"Image": str}).groupby("Dataset", sort=False):
        scores = pooled_scores(counts, ["Method", "Model"]).groupby("Method", sort=False)[["Accuracy", "Sensitivity", "Specificity", "Vessel accuracy"]]
        print(f"\n{dataset}\n{scores.mean().round(2).to_string()}\n")
        print(compare(counts, settings.method, settings.reference).round(2).to_string())


if __name__ == "__main__":
    main()

"""Describe transfer beyond Peter's training ranges, without selecting more hyperparameters."""

import joblib
import numpy as np
import pandas as pd

from scripts.train import FEATURES, WEIGHTS, select


def main():
    policy = joblib.load(WEIGHTS)
    train = pd.read_csv("results/ml_training_dataset.csv")[FEATURES]
    peter = pd.read_csv("results/external_image_quality.csv").query(
        "dataset=='Peter' and split=='test'"
    )
    yat = pd.read_csv("results/yat19_image_quality.csv")
    rows = []
    for name, df in [("Peter test", peter), ("YAT full", yat)]:
        X = df[FEATURES]
        scores = policy["model"].predict(X)
        choice = select(scores, policy["order"])
        outside = (X < train.min()) | (X > train.max())
        top = np.sort(scores, axis=1)
        print(
            name,
            pd.Series(choice).value_counts().to_dict(),
            "outside at least one",
            int(outside.any(axis=1).sum()),
            "median predicted margin",
            np.median(top[:, -1] - top[:, -2]),
        )
        for feature in FEATURES:
            rows.append(
                dict(
                    dataset=name,
                    feature=feature,
                    train_min=train[feature].min(),
                    train_max=train[feature].max(),
                    median=X[feature].median(),
                    outside_count=int(outside[feature].sum()),
                    outside_share=outside[feature].mean(),
                )
            )
    pd.DataFrame(rows).to_csv("results/selector_diagnostics.csv", index=False)


if __name__ == "__main__":
    main()

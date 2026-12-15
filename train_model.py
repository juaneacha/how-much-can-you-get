"""Prepare loan data, compare regressors, and train the deployed model."""

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge, SGDRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from loan_schema import CATEGORY_ENCODINGS, MODEL_FEATURES, TARGET_COLUMN


ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = ROOT_DIR / "Training Files" / "Loan_default.csv"
DEFAULT_MODEL_PATH = ROOT_DIR / "models" / "lin_reg.pkl"
EXCLUDED_COLUMNS = ("InterestRate", "DTIRatio", "Default")
REQUIRED_COLUMNS = (*MODEL_FEATURES, TARGET_COLUMN, *EXCLUDED_COLUMNS)


def load_dataset(path=DEFAULT_DATA_PATH):
    """Load the source CSV and fail clearly when its schema is unexpected."""
    data = pd.read_csv(path)
    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(data.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing_columns)}")
    return data


def prepare_training_data(data):
    """Encode categories, drop unused columns, and apply the original IQR filter."""
    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(data.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing_columns)}")

    prepared = data.drop(columns=list(EXCLUDED_COLUMNS)).copy()
    for column, encoding in CATEGORY_ENCODINGS.items():
        prepared[column] = prepared[column].map(encoding)
        if prepared[column].isna().any():
            raise ValueError(f"Dataset contains an unknown value in {column}.")

    prepared = prepared.apply(pd.to_numeric, errors="raise")
    quartiles = prepared.quantile([0.25, 0.75])
    lower_bound = quartiles.loc[0.25] - 1.5 * (quartiles.loc[0.75] - quartiles.loc[0.25])
    upper_bound = quartiles.loc[0.75] + 1.5 * (quartiles.loc[0.75] - quartiles.loc[0.25])
    inlier_rows = ~((prepared < lower_bound) | (prepared > upper_bound)).any(axis=1)
    prepared = prepared.loc[inlier_rows].dropna()

    return prepared.loc[:, MODEL_FEATURES], prepared.loc[:, TARGET_COLUMN]


def _model_candidates():
    return {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(
            alpha=100,
            solver="cholesky",
            tol=0.0001,
            random_state=42,
        ),
        "Lasso Regression": Lasso(
            alpha=0.1,
            precompute=True,
            positive=True,
            selection="random",
            random_state=42,
        ),
        "ElasticNet": ElasticNet(
            alpha=0.1,
            l1_ratio=0.9,
            selection="random",
            random_state=42,
        ),
        "SGD Regressor": SGDRegressor(
            n_iter_no_change=250,
            penalty=None,
            eta0=0.0001,
            max_iter=10000,
            random_state=42,
        ),
    }


def evaluate_models(features, target):
    """Compare the original model candidates on the same held-out split."""
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.25,
        random_state=True,
    )
    results = {}
    for name, model in _model_candidates().items():
        model.fit(x_train, y_train)
        prediction = model.predict(x_test)
        results[name] = {
            "mae": mean_absolute_error(y_test, prediction),
            "mse": mean_squared_error(y_test, prediction),
            "rmse": np.sqrt(mean_squared_error(y_test, prediction)),
            "r2": r2_score(y_test, prediction),
        }
    return pd.DataFrame.from_dict(results, orient="index")


def train_model(features, target, model_path=DEFAULT_MODEL_PATH):
    """Train and save the production LinearRegression model."""
    x_train, _, y_train, _ = train_test_split(
        features,
        target,
        test_size=0.25,
        random_state=True,
    )
    model = LinearRegression().fit(x_train, y_train)

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open("wb") as model_file:
        pickle.dump(model, model_file)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to the loan CSV")
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to save the trained model",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Compare the original candidate regressors before training",
    )
    args = parser.parse_args()

    features, target = prepare_training_data(load_dataset(args.data))
    if args.evaluate:
        print(evaluate_models(features, target).to_string(float_format=lambda value: f"{value:.2f}"))

    train_model(features, target, args.model)
    print(f"Trained model saved to {args.model}")
    print(f"Training rows after IQR filtering: {len(features)}")


if __name__ == "__main__":
    main()

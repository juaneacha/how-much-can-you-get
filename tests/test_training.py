import pickle
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from loan_schema import CATEGORY_ENCODINGS, MODEL_FEATURES
from train_model import evaluate_models, prepare_training_data, train_model


def make_training_data(row_count=50):
    rows = range(row_count)
    cycles = [index % 5 for index in rows]
    data = {
        "Age": [25 + value for value in cycles],
        "Income": [40000 + value * 2000 for value in cycles],
        "LoanAmount": [25000 + value * 1000 for value in cycles],
        "CreditScore": [600 + value * 20 for value in cycles],
        "MonthsEmployed": [10 + value * 5 for value in cycles],
        "NumCreditLines": [1 + value % 4 for value in cycles],
        "LoanTerm": [12 + value * 12 for value in cycles],
        "InterestRate": [5 + value for value in cycles],
        "DTIRatio": [0.1 + value * 0.05 for value in cycles],
        "Default": [value % 2 for value in cycles],
    }

    for column, categories in CATEGORY_ENCODINGS.items():
        labels = list(categories)
        data[column] = [labels[index % len(labels)] for index in rows]

    return pd.DataFrame(data)


class TrainingDataTests(unittest.TestCase):
    def test_preprocessing_uses_shared_feature_order_and_encodings(self):
        features, target = prepare_training_data(make_training_data())

        self.assertEqual(tuple(features.columns), MODEL_FEATURES)
        self.assertEqual(len(features), 50)
        self.assertEqual(len(target), 50)
        self.assertEqual(
            features.iloc[0].to_dict(),
            {
                "Age": 25,
                "Income": 40000,
                "CreditScore": 600,
                "MonthsEmployed": 10,
                "NumCreditLines": 1,
                "LoanTerm": 12,
                "Education": 0,
                "EmploymentType": 0,
                "MaritalStatus": 0,
                "HasMortgage": 0,
                "HasDependents": 0,
                "LoanPurpose": 0,
                "HasCoSigner": 0,
            },
        )

    def test_unknown_category_fails_with_column_name(self):
        data = make_training_data()
        data.loc[0, "Education"] = "Unknown"

        with self.assertRaisesRegex(ValueError, "unknown value in Education"):
            prepare_training_data(data)

    def test_training_saves_model_with_shared_features(self):
        features, target = prepare_training_data(make_training_data())

        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "models" / "loan.pkl"
            model = train_model(features, target, model_path)

            with model_path.open("rb") as model_file:
                saved_model = pickle.load(model_file)

        self.assertEqual(tuple(model.feature_names_in_), MODEL_FEATURES)
        self.assertEqual(tuple(saved_model.feature_names_in_), MODEL_FEATURES)

    def test_candidate_models_return_comparable_metrics(self):
        features, target = prepare_training_data(make_training_data())

        results = evaluate_models(features, target)

        self.assertEqual(
            list(results.columns),
            ["mae", "mse", "rmse", "r2"],
        )
        self.assertEqual(len(results), 5)


if __name__ == "__main__":
    unittest.main()

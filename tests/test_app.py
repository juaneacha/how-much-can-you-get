import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from app import app, form_to_features
from loan_schema import MODEL_FEATURES


VALID_FORM = {
    "Age": "35",
    "Income": "60000",
    "CreditScore": "700",
    "MonthsEmployed": "48",
    "NumCreditLines": "2",
    "LoanTerm": "36",
    "Education": "0",
    "EmploymentType": "3",
    "MaritalStatus": "1",
    "HasMortgage": "1",
    "HasDependents": "0",
    "LoanPurpose": "3",
    "HasCoSigner": "1",
}


class PredictionInputTests(unittest.TestCase):
    def test_features_match_the_trained_model_order(self):
        features = form_to_features(VALID_FORM)

        self.assertEqual(
            MODEL_FEATURES,
            (
                "Age",
                "Income",
                "CreditScore",
                "MonthsEmployed",
                "NumCreditLines",
                "LoanTerm",
                "Education",
                "EmploymentType",
                "MaritalStatus",
                "HasMortgage",
                "HasDependents",
                "LoanPurpose",
                "HasCoSigner",
            ),
        )
        self.assertEqual(features, [35, 60000, 700, 48, 2, 36, 0, 3, 1, 1, 0, 3, 1])

    def test_numeric_range_is_validated(self):
        invalid_form = {**VALID_FORM, "CreditScore": "200"}

        with self.assertRaisesRegex(ValueError, "Credit Score must be between 300 and 850"):
            form_to_features(invalid_form)

    def test_unknown_category_is_rejected(self):
        invalid_form = {**VALID_FORM, "Education": "9"}

        with self.assertRaisesRegex(ValueError, "Select a valid Education"):
            form_to_features(invalid_form)

    def test_non_finite_numbers_are_rejected(self):
        invalid_form = {**VALID_FORM, "Income": "nan"}

        with self.assertRaisesRegex(ValueError, "Enter a valid Income"):
            form_to_features(invalid_form)


class PredictionRouteTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_home_page_renders_original_theme_and_form(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"How Much Money Can You Get For A Loan?", response.content)
        self.assertIn(b"background_pic.jpg", self.client.get("/static/styles.css").content)
        self.assertEqual(self.client.get("/static/background_pic.jpg").status_code, 200)

    def test_prediction_uses_model_feature_order(self):
        model = Mock()
        model.predict.return_value = [123456.4]

        with patch("app.get_model", return_value=model):
            response = self.client.post("/predict", data=VALID_FORM)

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"$123,456", response.content)
        model.predict.assert_called_once()
        model_input = model.predict.call_args.args[0]
        self.assertEqual(tuple(model_input.columns), MODEL_FEATURES)
        self.assertEqual(
            model_input.iloc[0].tolist(),
            [35, 60000, 700, 48, 2, 36, 0, 3, 1, 1, 0, 3, 1],
        )

    def test_invalid_input_is_shown_on_the_form(self):
        response = self.client.post(
            "/predict",
            data={**VALID_FORM, "CreditScore": "200"},
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn(b"Credit Score must be between 300 and 850", response.content)


if __name__ == "__main__":
    unittest.main()

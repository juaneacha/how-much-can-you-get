import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from app import app, form_to_features


class PredictionInputTests(unittest.TestCase):
    def test_form_values_follow_model_feature_order(self):
        features = form_to_features(
            {
                "NumCreditLines": "2",
                "CreditScore": "700",
                "age": "35",
                "Income": "60000",
                "MonthsEmployed": "48",
                "LoanTerm": "36",
                "EmploymentType": "0",
                "MaritalStatus": "1",
                "HasDependents": "1",
                "LoanPurpose": "3",
                "Education": "0",
                "HasMortgage": "1",
                "HasCoSigner": "1",
            }
        )

        self.assertEqual(features, [[2, 700, 35, 60000, 48, 36, 0, 1, 1, 3, 0, 1, 1]])

    def test_invalid_range_is_rejected(self):
        form = {
            "NumCreditLines": "2",
            "CreditScore": "200",
            "age": "35",
            "Income": "60000",
            "MonthsEmployed": "48",
            "LoanTerm": "36",
            "EmploymentType": "0",
            "MaritalStatus": "1",
            "HasDependents": "1",
            "LoanPurpose": "3",
            "Education": "0",
            "HasMortgage": "1",
            "HasCoSigner": "1",
        }

        with self.assertRaises(ValueError):
            form_to_features(form)


class PredictionRouteTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_home_page_renders(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"How Much Money Can You Get", response.content)

    def test_prediction_uses_parsed_form_features(self):
        model = Mock()
        model.predict.return_value = [123456.4]
        form_data = {
            "NumCreditLines": "2",
            "CreditScore": "700",
            "age": "35",
            "Income": "60000",
            "MonthsEmployed": "48",
            "LoanTerm": "36",
            "EmploymentType": "0",
            "MaritalStatus": "1",
            "HasDependents": "1",
            "LoanPurpose": "3",
            "Education": "0",
            "HasMortgage": "1",
            "HasCoSigner": "1",
        }

        with patch("app.get_model", return_value=model):
            response = self.client.post("/predict", data=form_data)

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"$123,456", response.content)
        model.predict.assert_called_once()

    def test_invalid_input_is_shown_on_the_form(self):
        response = self.client.post(
            "/predict",
            data={
                "NumCreditLines": "2",
                "CreditScore": "200",
                "age": "35",
            },
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn(b"Enter a valid", response.content)


if __name__ == "__main__":
    unittest.main()

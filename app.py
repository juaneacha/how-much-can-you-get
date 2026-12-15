"""FastAPI application for estimating a potential loan amount."""

import math
import pickle
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles


ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT_DIR / "models" / "lin_reg.pkl"

app = FastAPI()
templates = Jinja2Templates(directory=str(ROOT_DIR / "templates"))
app.mount("/static", StaticFiles(directory=str(ROOT_DIR / "templates")), name="static")


@lru_cache(maxsize=1)
def get_model():
    """Load the model once, using a path independent of the launch directory."""
    with MODEL_PATH.open("rb") as model_file:
        return pickle.load(model_file)


def _form_number(form, field):
    try:
        value = float(form[field])
    except (KeyError, TypeError, ValueError):
        raise ValueError(f"Enter a valid {field}.") from None

    if not math.isfinite(value):
        raise ValueError(f"Enter a valid {field}.")
    return value


def form_to_features(form):
    """Parse form fields in the feature order used to train the saved model."""
    features = [
        _form_number(form, "NumCreditLines"),
        _form_number(form, "CreditScore"),
        _form_number(form, "age"),
        _form_number(form, "Income"),
        _form_number(form, "MonthsEmployed"),
        _form_number(form, "LoanTerm"),
        _form_number(form, "EmploymentType"),
        _form_number(form, "MaritalStatus"),
        _form_number(form, "HasDependents"),
        _form_number(form, "LoanPurpose"),
        _form_number(form, "Education"),
        _form_number(form, "HasMortgage"),
        _form_number(form, "HasCoSigner"),
    ]

    limits = (
        (1, 4, "Number of Credit Lines"),
        (300, 850, "Credit Score"),
        (18, 99, "Age"),
        (15000, 150000, "Income"),
        (0, 120, "Months Employed"),
        (12, 60, "Loan Term"),
    )
    for (minimum, maximum, label), value in zip(limits, features):
        if value < minimum or value > maximum:
            raise ValueError(f"{label} must be between {minimum} and {maximum}.")

    if any(value < 0 for value in features[6:]):
        raise ValueError("Please select a value for each category.")

    return [features]


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"request": request},
    )


@app.post("/predict", response_class=HTMLResponse)
async def predict(request: Request):
    form = await request.form()
    try:
        features = form_to_features(form)
    except ValueError as error:
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={"request": request, "error_message": str(error)},
            status_code=400,
        )

    prediction = float(get_model().predict(features)[0])
    if not math.isfinite(prediction):
        raise ValueError("The model returned an invalid loan estimate.")

    loan_amount = max(0, round(prediction))
    return templates.TemplateResponse(
        request=request,
        name="results_page.html",
        context={
            "request": request,
            "loan_amount": f"${loan_amount:,}",
        },
    )

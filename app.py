"""FastAPI application for estimating a potential loan amount."""

import math
import pickle
from functools import lru_cache
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from loan_schema import CATEGORY_ENCODINGS, MODEL_FEATURES, NUMERIC_LIMITS


ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT_DIR / "models" / "lin_reg.pkl"
TEMPLATES_DIR = ROOT_DIR / "templates"
STATIC_DIR = ROOT_DIR / "static"

app = FastAPI()
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


@lru_cache(maxsize=1)
def get_model():
    """Load the model once, using a path independent of the launch directory."""
    with MODEL_PATH.open("rb") as model_file:
        model = pickle.load(model_file)

    model_features = getattr(model, "feature_names_in_", None)
    if model_features is None or tuple(model_features) != MODEL_FEATURES:
        raise ValueError("The saved model feature order does not match the application schema.")
    return model


def _form_number(form, field):
    try:
        value = float(form[field])
    except (KeyError, TypeError, ValueError):
        raise ValueError(f"Enter a valid {field}.") from None

    if not math.isfinite(value):
        raise ValueError(f"Enter a valid {field}.")
    return value


def form_to_features(form):
    """Parse and validate form values in the trained model's feature order."""
    values = {field: _form_number(form, field) for field in MODEL_FEATURES}

    for field, (minimum, maximum, label) in NUMERIC_LIMITS.items():
        value = values[field]
        if value < minimum or value > maximum:
            raise ValueError(f"{label} must be between {minimum} and {maximum}.")

    for field, encoding in CATEGORY_ENCODINGS.items():
        if values[field] not in encoding.values():
            raise ValueError(f"Select a valid {field}.")

    return [values[field] for field in MODEL_FEATURES]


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

    model_input = pd.DataFrame([features], columns=MODEL_FEATURES)
    prediction = float(get_model().predict(model_input)[0])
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

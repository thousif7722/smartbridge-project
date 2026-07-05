from __future__ import annotations

import os

from flask import Flask, flash, redirect, render_template, request, session, url_for

from src.model_utils import (
    FEATURE_LABELS,
    INPUT_RULES,
    SAMPLE_INPUTS,
    dataset_summary,
    ensure_model_artifacts,
    predict_hdi,
    validate_prediction_input,
)


app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "hdi-predictor-dev-secret")

ensure_model_artifacts()


@app.context_processor
def inject_globals():
    return {
        "app_name": "Human Development Index (HDI) Predictor",
        "feature_labels": FEATURE_LABELS,
        "input_rules": INPUT_RULES,
    }


@app.route("/")
def home():
    return render_template("home.html", summary=dataset_summary())


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "POST":
        values, errors = validate_prediction_input(request.form)

        if errors:
            for error in errors:
                flash(error, "danger")
            return render_template(
                "predict.html",
                form_values=request.form,
                sample_inputs=SAMPLE_INPUTS,
            )

        result = predict_hdi(values)
        session["prediction_result"] = result
        return redirect(url_for("result"))

    return render_template(
        "predict.html",
        form_values={},
        sample_inputs=SAMPLE_INPUTS,
    )


@app.route("/result")
def result():
    prediction_result = session.get("prediction_result")
    if not prediction_result:
        flash("Please submit the prediction form first.", "warning")
        return redirect(url_for("predict"))

    return render_template("result.html", result=prediction_result)


@app.errorhandler(404)
def page_not_found(error):
    return render_template("404.html"), 404


if __name__ == "__main__":
    app.run(debug=True)


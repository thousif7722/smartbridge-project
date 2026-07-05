# Human Development Index (HDI) Predictor

A Flask-based Machine Learning web application that predicts a country's Human Development Index score using health, education, and income indicators.

The app includes a polished Bootstrap UI, a Linear Regression model, CSV dataset, saved Pickle artifacts, and a reproducible training pipeline.

![HDI Predictor Architecture](docs/HDI_Predictor_Architecture_Diagram.png)

## Features

- Home page with project introduction and workflow overview
- Prediction page with input validation
- Result page with predicted HDI score, category, confidence, and recommendation
- Linear Regression model trained with scikit-learn
- CSV dataset included in `data/hdi_dataset.csv`
- Pickle model artifacts included in `model/`
- EDA chart generation using Matplotlib and Seaborn
- Ready for GitHub submission and local mentor testing

## Technology Stack

- Python
- Flask
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Pickle
- HTML5
- CSS3
- Bootstrap 5
- JavaScript

## Project Structure

```text
hdi-predictor/
  app.py
  train_model.py
  requirements.txt
  Procfile
  README.md
  data/
    hdi_dataset.csv
  model/
    hdi_model.pkl
    label_encoder.pkl
    feature_columns.pkl
  reports/
    correlation_heatmap.png
    gni_vs_hdi.png
    hdi_distribution.png
  src/
    model_utils.py
  static/
    css/style.css
    js/main.js
  templates/
    base.html
    home.html
    predict.html
    result.html
    404.html
  docs/
    HDI_Predictor_Architecture_Diagram.png
```

## How to Run Locally

### 1. Create a virtual environment

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Train the model

The trained model files are already included. To regenerate them:

```bash
python train_model.py
```

This creates:

- `model/hdi_model.pkl`
- `model/label_encoder.pkl`
- `model/feature_columns.pkl`
- EDA charts inside `reports/`

### 4. Start the Flask app

```bash
python app.py
```

Open this URL in your browser:

```text
http://127.0.0.1:5000
```

## Input Fields

The prediction form accepts:

- Country Name
- Life Expectancy
- Mean Years of Schooling
- Expected Years of Schooling
- Gross National Income (GNI) Per Capita

## HDI Category Rules

```text
Very High: HDI >= 0.800
High:      HDI >= 0.700 and < 0.800
Medium:    HDI >= 0.550 and < 0.700
Low:       HDI < 0.550
```

## Flask Routes

```text
/         Home page
/predict  Prediction form and POST prediction handler
/result   Prediction result page
```

## Model Pipeline

1. Load CSV dataset with Pandas
2. Clean missing values and duplicates
3. Select ML features
4. Split dataset into train and test sets
5. Train Linear Regression model
6. Evaluate using R2 Score, MAE, MSE, and RMSE
7. Save model with Pickle
8. Load model dynamically in Flask
9. Predict HDI score from user input
10. Classify score into HDI category

## GitHub Upload Steps

From inside the `hdi-predictor` folder:

```bash
git init
git add .
git commit -m "Initial HDI predictor Flask app"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPOSITORY_NAME.git
git push -u origin main
```

Replace `YOUR_USERNAME` and `YOUR_REPOSITORY_NAME` with your GitHub details.

## Notes

This project is designed for academic demonstration. Predictions are based on the included sample dataset and should not be treated as official HDI estimates.


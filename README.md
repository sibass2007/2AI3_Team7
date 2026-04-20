# Titanic Survival Prediction

This project predicts whether a Titanic passenger survived using a Logistic Regression machine learning model.

## Team Members

- Lohar Vikram Gautamkumar (team lead)
- Sahil Bhandare
- Rishu Rajkumar Singh
- R Likhith Sai
- Bonam Sai Satya Thansush
- Siba Sankar Sahu
- Shubham Gupta

## Project Objective

- Load and clean Titanic train/test datasets.
- Convert categorical columns into model-ready numeric features.
- Train and evaluate a Logistic Regression model.
- Generate predictions for unseen passengers.
- Save the trained model, scaler, and feature order for reuse in the web app.

## Files

- `main.py` - trains the model, evaluates it, saves predictions and model artifacts.
- `App.py` - Flask web app for single-passenger survival prediction.
- `index.html` - web form used by the Flask app.
- `Titanic_train.csv` - required training dataset.
- `Titanic_test.csv` - required test dataset for batch predictions.
- `titanic_predictions.csv` - generated predictions from `main.py`.
- `titanic_model.pkl`, `scaler.pkl`, `feature_columns.pkl` - generated model artifacts.

## Requirements

Install the required Python packages:

```bash
pip install pandas numpy scikit-learn flask
```

## Run Training

Place `Titanic_train.csv` and `Titanic_test.csv` in the same folder as `main.py`, then run:

```bash
python main.py
```

This prints accuracy, confusion matrix, and classification report. It also creates:

- `titanic_predictions.csv`
- `titanic_model.pkl`
- `scaler.pkl`
- `feature_columns.pkl`

## Run Web App

After training, or with `Titanic_train.csv` available, run:

```bash
python App.py
```

Open the local Flask URL shown in the terminal, usually:

```text
http://127.0.0.1:5000
```

## Model Workflow

1. Load Titanic CSV data.
2. Drop high-cardinality or sparse columns: `PassengerId`, `Name`, `Ticket`, `Cabin`.
3. Fill missing values:
   - `Age` with training median.
   - `Embarked` with training mode.
   - `Fare` with training median for test rows.
4. Apply one-hot encoding with `pd.get_dummies`.
5. Align test/web input columns to the exact training feature order.
6. Scale numeric features with `StandardScaler`.
7. Train `LogisticRegression`.
8. Evaluate and save outputs.

## Typical Accuracy

The Logistic Regression model usually reaches around 78-82% validation accuracy depending on the train/validation split.

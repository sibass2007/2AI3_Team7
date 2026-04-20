from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from flask import Flask, render_template, request
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent
TRAIN_FILE = BASE_DIR / "Titanic_train.csv"
MODEL_FILE = BASE_DIR / "titanic_model.pkl"
SCALER_FILE = BASE_DIR / "scaler.pkl"
FEATURES_FILE = BASE_DIR / "feature_columns.pkl"

app = Flask(__name__, template_folder=str(BASE_DIR))


def prepare_training_data():
    if not TRAIN_FILE.exists():
        raise FileNotFoundError("Titanic_train.csv was not found in the project folder.")

    df = pd.read_csv(TRAIN_FILE)
    df = df.drop(columns=["PassengerId", "Name", "Ticket", "Cabin"])
    df["Age"] = df["Age"].fillna(df["Age"].median())
    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
    df = pd.get_dummies(df, drop_first=True)

    X = df.drop("Survived", axis=1)
    y = df["Survived"]
    return X, y


def train_model():
    X, y = prepare_training_data()
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_scaled, y_train)

    return model, scaler, list(X.columns)


def load_or_train_model():
    if MODEL_FILE.exists() and SCALER_FILE.exists() and FEATURES_FILE.exists():
        with MODEL_FILE.open("rb") as file:
            model = pickle.load(file)
        with SCALER_FILE.open("rb") as file:
            scaler = pickle.load(file)
        with FEATURES_FILE.open("rb") as file:
            feature_columns = pickle.load(file)
        return model, scaler, feature_columns

    return train_model()


try:
    model, scaler, feature_columns = load_or_train_model()
    startup_error = None
except Exception as error:
    model, scaler, feature_columns = None, None, []
    startup_error = str(error)


@app.route("/")
def home():
    return render_template("index.html", prediction=startup_error)


@app.route("/predict", methods=["POST"])
def predict():
    if startup_error:
        return render_template("index.html", prediction="Error: " + startup_error)

    try:
        input_row = pd.DataFrame(
            [
                {
                    "Pclass": int(request.form["pclass"]),
                    "Age": float(request.form["age"]),
                    "SibSp": int(request.form["sibsp"]),
                    "Parch": int(request.form["parch"]),
                    "Fare": float(request.form["fare"]),
                    "Sex_male": 1 if request.form["sex"] == "male" else 0,
                    "Embarked_Q": 1 if request.form["embarked"] == "Q" else 0,
                    "Embarked_S": 1 if request.form["embarked"] == "S" else 0,
                }
            ]
        )
        input_row = input_row.reindex(columns=feature_columns, fill_value=0)
        input_scaled = scaler.transform(input_row)
        prediction = model.predict(input_scaled)[0]
        probability = np.max(model.predict_proba(input_scaled)[0]) * 100

        status = "Survived" if prediction == 1 else "Not Survived"
        result = f"{status} ({probability:.1f}% confidence)"
        return render_template("index.html", prediction=result)

    except Exception as error:
        return render_template("index.html", prediction="Error: " + str(error))


if __name__ == "__main__":
    app.run(debug=True)

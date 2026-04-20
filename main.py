from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent
TRAIN_FILE = BASE_DIR / "Titanic_train.csv"
TEST_FILE = BASE_DIR / "Titanic_test.csv"
MODEL_FILE = BASE_DIR / "titanic_model.pkl"
SCALER_FILE = BASE_DIR / "scaler.pkl"
FEATURES_FILE = BASE_DIR / "feature_columns.pkl"
PREDICTIONS_FILE = BASE_DIR / "titanic_predictions.csv"


# ==============================
# Step 1: Load Dataset
# ==============================
def load_data():
    """Load Titanic train and test CSV files from the project folder."""
    if not TRAIN_FILE.exists() or not TEST_FILE.exists():
        missing = [str(path.name) for path in (TRAIN_FILE, TEST_FILE) if not path.exists()]
        raise FileNotFoundError(
            "Missing dataset file(s): "
            + ", ".join(missing)
            + ". Place them in the same folder as main.py."
        )

    return pd.read_csv(TRAIN_FILE), pd.read_csv(TEST_FILE)


# ==============================
# Step 2: Data Preprocessing
# ==============================
def preprocess_data(train_df, test_df):
    """Clean and encode train/test data while keeping matching columns."""
    train_df = train_df.copy()
    test_df = test_df.copy()

    # Save PassengerId for final prediction output.
    test_passenger_ids = test_df["PassengerId"].copy()

    # Drop columns that are not useful for basic Logistic Regression training.
    drop_columns = ["PassengerId", "Name", "Ticket", "Cabin"]
    train_df = train_df.drop(columns=drop_columns)
    test_df = test_df.drop(columns=drop_columns)

    # Use training data statistics to fill missing values.
    train_age_median = train_df["Age"].median()
    train_fare_median = train_df["Fare"].median()
    train_embarked_mode = train_df["Embarked"].mode()[0]

    train_df["Age"] = train_df["Age"].fillna(train_age_median)
    test_df["Age"] = test_df["Age"].fillna(train_age_median)
    train_df["Embarked"] = train_df["Embarked"].fillna(train_embarked_mode)
    test_df["Embarked"] = test_df["Embarked"].fillna(train_embarked_mode)
    test_df["Fare"] = test_df["Fare"].fillna(train_fare_median)

    # Convert categorical columns like Sex and Embarked into numeric columns.
    train_df = pd.get_dummies(train_df, drop_first=True)
    test_df = pd.get_dummies(test_df, drop_first=True)

    # Split features and target, then align test columns with train columns.
    X = train_df.drop("Survived", axis=1)
    y = train_df["Survived"]
    test_df = test_df.reindex(columns=X.columns, fill_value=0)

    return X, y, test_df, test_passenger_ids


# ==============================
# Step 3: Train-Test Split, Scaling, and Model Training
# ==============================
def train_model(X, y):
    # Split training data into train and validation sets.
    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale features so all numeric columns use a similar range.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_valid_scaled = scaler.transform(X_valid)

    # Train Logistic Regression model.
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_scaled, y_train)

    # Evaluate model performance on validation data.
    y_pred = model.predict(X_valid_scaled)
    print("Accuracy:", round(accuracy_score(y_valid, y_pred), 4))
    print("\nConfusion Matrix:\n", confusion_matrix(y_valid, y_pred))
    print("\nClassification Report:\n", classification_report(y_valid, y_pred))

    return model, scaler


# ==============================
# Step 4: Predict Test Data and Save Outputs
# ==============================
def save_outputs(model, scaler, feature_columns, test_df, passenger_ids):
    # Apply the same scaler to the final test dataset.
    test_scaled = scaler.transform(test_df)
    test_predictions = model.predict(test_scaled)

    # Save Kaggle-style prediction output.
    output = pd.DataFrame(
        {
            "PassengerId": passenger_ids,
            "Survived": test_predictions,
        }
    )
    output.to_csv(PREDICTIONS_FILE, index=False)

    # Save model, scaler, and feature columns for reuse in App.py.
    with MODEL_FILE.open("wb") as file:
        pickle.dump(model, file)

    with SCALER_FILE.open("wb") as file:
        pickle.dump(scaler, file)

    with FEATURES_FILE.open("wb") as file:
        pickle.dump(list(feature_columns), file)

    print("\nSaved:")
    print(f"- {PREDICTIONS_FILE.name}")
    print(f"- {MODEL_FILE.name}")
    print(f"- {SCALER_FILE.name}")
    print(f"- {FEATURES_FILE.name}")


# ==============================
# Step 5: Run Complete Workflow
# ==============================
def main():
    # Load train/test CSV files.
    train_df, test_df = load_data()

    # Clean data and prepare model inputs.
    X, y, test_df, passenger_ids = preprocess_data(train_df, test_df)

    # Train and evaluate the model.
    model, scaler = train_model(X, y)

    # Save predictions and model files.
    save_outputs(model, scaler, X.columns, test_df, passenger_ids)


if __name__ == "__main__":
    main()

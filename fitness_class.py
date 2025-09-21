from state_clean import AgentState
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

class FitnessPredictor:
    """
    This class is needed for loading the saved model.
    """
    def __init__(self):
        self.scaler = StandardScaler()
        self.best_model = None
        self.best_model_name = None
        self.features = None

    def preprocess_data(self, df: pd.DataFrame, training=True):
        df = df.copy()

        # Convert columns to numeric
        numeric_cols = ["age", "height_cm", "weight_kg", "heart_rate",
                        "blood_pressure", "sleep_hours", "nutrition_quality",
                        "activity_index", "smokes", "gender"]
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # BMI
        df["bmi"] = df["weight_kg"] / ((df["height_cm"] / 100) ** 2)

        # Age group
        df["age_group"] = pd.cut(
            df["age"], bins=[0, 18, 30, 50, 150],
            labels=[0, 1, 2, 3],
            include_lowest=True
        ).astype("Int64")

        # BMI category
        df["bmi_category"] = pd.cut(
            df["bmi"], bins=[0, 18.5, 25, 30, 100],
            labels=[0, 1, 2, 3],
            include_lowest=True
        ).astype("Int64")

        # Health score
        df["health_score"] = (
            (df["sleep_hours"].fillna(0) * 0.2) +
            (df["nutrition_quality"].fillna(0) * 0.3) +
            (df["activity_index"].fillna(0) * 0.3) -
            (df["smokes"].fillna(0) * 2)
        )

        # Target separation
        y = None
        if "is_fit" in df.columns:
            y = df["is_fit"]
            df = df.drop(columns=["is_fit"])

        # Fill NaN values
        df = df.fillna(0)

        return df, y

    def fit(self, df: pd.DataFrame):
        X, y = self.preprocess_data(df)
        self.features = X.columns

        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # Scale
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        # Models
        models = {
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "Random Forest": RandomForestClassifier(),
        }

        best_acc = 0
        for name, model in models.items():
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            acc = accuracy_score(y_test, y_pred)
            print(f"{name} Accuracy: {acc:.4f}")

            if acc > best_acc:
                best_acc = acc
                self.best_model = model
                self.best_model_name = name

        print(f"✅ Best model: {self.best_model_name} ({best_acc:.4f})")

    def predict(self, df: pd.DataFrame):
        df_processed, _ = self.preprocess_data(df, training=False)
        # Fill missing features
        for col in self.features:
            if col not in df_processed.columns:
                df_processed[col] = 0
        df_processed = df_processed[self.features]

        X_scaled = self.scaler.transform(df_processed)
        return self.best_model.predict(X_scaled)

    def save(self, path="./resources/fitness_model.pkl"):
        joblib.dump(self, path)
        print(f"📦 Model saved: {path}")

    @staticmethod
    def load(path="./resources/fitness_model.pkl"):
        return joblib.load(path)

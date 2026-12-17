import json
import os
import joblib

from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


def main():

    # Create directories if they don't exist
    os.makedirs("data", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    # Load Iris dataset
    iris = load_iris(as_frame=True)
    df = iris.frame

    # Save dataset as CSV
    df.to_csv("data/iris.csv", index=False)

    # Separate features and target
    X = df.drop(columns=["target"])
    y = df["target"]

    # Split dataset into training and testing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Initialize Random Forest model
    clf = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    # Train model
    clf.fit(X_train, y_train)

    # Make predictions
    predictions = clf.predict(X_test)

    # Calculate accuracy
    acc = accuracy_score(y_test, predictions)

    # Save trained model
    joblib.dump(clf, "models/iris_rf.joblib")

    # Save evaluation metrics
    with open("models/metrics.json", "w") as f:
        json.dump(
            {"accuracy": round(acc, 4)},
            f,
            indent=2
        )

    print(f"Training complete. Accuracy: {acc:.4f}")


if __name__ == "__main__":
    main()

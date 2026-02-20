import pandas as pd
import joblib
from sklearn.metrics import classification_report
import os

def main():
    model = joblib.load("models/model.pkl")
    X_test = pd.read_csv("data/processed/X_test.csv")
    y_test = pd.read_csv("data/processed/y_test.csv")

    predictions = model.predict(X_test)

    report = classification_report(y_test, predictions)

    os.makedirs("results", exist_ok=True)

    with open("results/metrics.txt", "w") as f:
        f.write(report)

    print("Evaluation completed successfully.")
    print(report)

if __name__ == "__main__":
    main()
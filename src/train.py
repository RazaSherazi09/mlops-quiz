import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import os

def main():
    X_train = pd.read_csv("data/processed/X_train.csv")
    X_test = pd.read_csv("data/processed/X_test.csv")
    y_train = pd.read_csv("data/processed/y_train.csv")
    y_test = pd.read_csv("data/processed/y_test.csv")

    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train.values.ravel())

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/model.pkl")

    print(f"Model trained successfully. Accuracy: {accuracy:.4f}")
    
    print("Feature branch modification successful.")

if __name__ == "__main__":
    main()
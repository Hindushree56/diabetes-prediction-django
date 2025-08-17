import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
import joblib
import os

# Load dataset
df = pd.read_csv("dataset/diabetes.csv")

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Build pipeline: Scaling + RandomForest
model = Pipeline([
    ("scaler", StandardScaler()),   # Normalize features
    ("rf", RandomForestClassifier(
        n_estimators=200,           # more trees → better accuracy
        max_depth=10,               # prevents overfitting
        random_state=42,
        class_weight="balanced"     # helps with class imbalance
    ))
])

# Train model
model.fit(X_train, y_train)

# Save trained model
MODEL_PATH = os.path.join("core", "diabetes_model.pkl")
joblib.dump(model, MODEL_PATH)

# Evaluate accuracy on test set
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

# Cross-validation score (for better evaluation)
cv_scores = cross_val_score(model, X, y, cv=5, scoring="accuracy")

print(f"✅ Model trained and saved at {MODEL_PATH}")
print(f"📊 Test Accuracy: {accuracy * 100:.2f}%")
print(f"📊 Cross-validation Accuracy: {cv_scores.mean() * 100:.2f}% ± {cv_scores.std() * 100:.2f}")

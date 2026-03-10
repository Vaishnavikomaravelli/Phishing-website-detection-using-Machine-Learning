import pandas as pd
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

print("Loading feature datasets...")

# Load datasets
legit = pd.read_csv("../extracted_csv_files/legitimate-urls.csv")
phish = pd.read_csv("../extracted_csv_files/phishing-urls.csv")

# Add labels manually
legit["label"] = 0
phish["label"] = 1

# Combine datasets
data = pd.concat([legit, phish], ignore_index=True)

print("Dataset Shape:", data.shape)

# Remove string columns automatically
data = data.select_dtypes(include=['int64','float64'])

# Separate features and label
X = data.drop("label", axis=1)
y = data["label"]

print("Label Distribution:")
print(y.value_counts())

# Save feature column order
pickle.dump(X.columns, open("feature_columns.pkl", "wb"))

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)

# Save trained model
pickle.dump(model, open("RandomForestModel.sav", "wb"))

print("Model trained and saved successfully!")
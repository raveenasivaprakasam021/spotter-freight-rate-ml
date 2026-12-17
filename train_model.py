import pandas as pd
import numpy as np
import joblib
import os

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# Create folders
os.makedirs("models", exist_ok=True)


# ==========================================
# 1. LOAD TRAINING DATA
# ==========================================

print("\nLoading training data...")

df = pd.read_csv("data/train_test.csv")

df["date"] = pd.to_datetime(df["date"])

print("Training dataset:", df.shape)


# ==========================================
# 2. FEATURE ENGINEERING
# ==========================================

def create_features(data):

    data = data.copy()

    data["date"] = pd.to_datetime(data["date"])

    data["month"] = data["date"].dt.month
    data["day"] = data["date"].dt.day
    data["day_of_week"] = data["date"].dt.dayofweek
    data["day_of_year"] = data["date"].dt.dayofyear

    data["month_sin"] = np.sin(
        2 * np.pi * data["month"] / 12
    )

    data["month_cos"] = np.cos(
        2 * np.pi * data["month"] / 12
    )

    data = data.drop(
        columns=["load_id", "date", "posted_rate", "predicted_rate"],
        errors="ignore"
    )

    return data


X = create_features(df)

y = df["posted_rate"]


# Store feature columns
feature_columns = X.columns.tolist()


# Identify columns
categorical = X.select_dtypes(
    include=["object"]
).columns.tolist()

numerical = X.select_dtypes(
    exclude=["object"]
).columns.tolist()


# ==========================================
# 3. PREPROCESSING
# ==========================================

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numerical),
    ("cat", categorical_transformer, categorical)
])


# ==========================================
# 4. CHRONOLOGICAL DATA SPLIT
# ==========================================

dates = pd.to_datetime(df["date"])

split_date = pd.Timestamp("2025-10-01")

train_mask = dates < split_date
valid_mask = dates >= split_date

X_train = X.loc[train_mask]
X_valid = X.loc[valid_mask]

y_train = y.loc[train_mask]
y_valid = y.loc[valid_mask]

print("\nTraining rows:", len(X_train))
print("Validation rows:", len(X_valid))


# ==========================================
# 5. MODEL COMPARISON
# ==========================================

models = {
    "Extra Trees": ExtraTreesRegressor(
        n_estimators=200,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
}

best_mae = float("inf")
best_name = None

for name, model in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    print("\nTraining:", name)

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_valid)

    mae = mean_absolute_error(y_valid, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_valid, predictions)
    )

    r2 = r2_score(y_valid, predictions)

    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R2 Score:", round(r2, 4))

    if mae < best_mae:

        best_mae = mae
        best_name = name


print("\nBest Model:", best_name)


# ==========================================
# 6. TRAIN BEST MODEL ON FULL DATASET
# ==========================================

print(f"\nTraining final {best_name} model...")

final_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", clone(models[best_name]))
])

final_model.fit(X, y)


# Save model and feature information
joblib.dump(
    {
        "model": final_model,
        "feature_columns": feature_columns
    },
    "models/best_model.pkl"
)

print("\nModel saved successfully!")


# ==========================================
# 7. VALIDATION PREDICTIONS
# ==========================================

print("\nGenerating validation predictions...")

validation = pd.read_csv("data/validation.csv")

validation_ids = validation["load_id"].copy()

X_test = create_features(validation)

# Match training feature columns
X_test = X_test.reindex(
    columns=feature_columns
)

validation_predictions = final_model.predict(X_test)

validation_predictions = np.maximum(
    validation_predictions, 0.01
)

# Read prediction template
template = pd.read_csv(
    "data/validation_predictions_template.csv"
)

prediction_map = dict(
    zip(validation_ids, validation_predictions)
)

template["predicted_rate"] = template["load_id"].map(
    prediction_map
)

if template["predicted_rate"].isna().any():
    raise ValueError("Some validation loads were not predicted!")

template.to_csv(
    "validation_predictions.csv",
    index=False
)

print("Validation predictions saved!")
print("Total predictions:", len(template))


# ==========================================
# 8. DECEMBER PREDICTIONS
# ==========================================

print("\nGenerating December predictions...")

december = pd.read_csv(
    "data/december-chart-inputs.csv"
)

X_december = create_features(december)

X_december = X_december.reindex(
    columns=feature_columns
)

december_rates = final_model.predict(X_december)

december["predicted_rate"] = np.maximum(
    december_rates, 0.01
)

december.to_csv(
    "data/december-chart-inputs.csv",
    index=False
)

print("December predictions saved!")
print("Total December predictions:", len(december))


# ==========================================
# 9. COMPLETED
# ==========================================

print("\n===================================")
print("FREIGHT RATE PREDICTION COMPLETED!")
print("===================================")

print("Best Model:", best_name)
print("Validation MAE:", round(best_mae, 2))

print("\nGenerated Files:")
print("1. models/best_model.pkl")
print("2. validation_predictions.csv")
print("3. data/december-chart-inputs.csv")
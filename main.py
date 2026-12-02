
# ============================================================
# NASA C-MAPSS FD001
# Remaining Useful Life Prediction
# Data Analysis and Feature Engineering
# ============================================================


# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns



from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

# ============================================================
# 2. DATA LOADING
# ============================================================

columns = [
    "engine_id",
    "cycle",
    "setting_1",
    "setting_2",
    "setting_3"
]

sensor_columns = [
    f"sensor_{i}" for i in range(1, 22)
]

columns = columns + sensor_columns

train = pd.read_csv(
    "data/train_FD001.txt",
    sep=r"\s+",
    header=None,
    names=columns
)

test = pd.read_csv(
    "data/test_FD001.txt",
    sep=r"\s+",
    header=None,
    names=columns
)

rul = pd.read_csv(
    "data/RUL_FD001.txt",
    header=None,
    names=["RUL"]
)

# Sort by engine and cycle
train = train.sort_values(
    ["engine_id", "cycle"]
).reset_index(drop=True)

test = test.sort_values(
    ["engine_id", "cycle"]
).reset_index(drop=True)


# ============================================================
# 3. DATA INSPECTION
# ============================================================

print("\n--- DATA SHAPES ---")

print("Train:", train.shape)
print("Test:", test.shape)
print("RUL:", rul.shape)

print("\n--- FIRST FIVE ROWS ---")
print(train.head())

print("\n--- DATA INFORMATION ---")
train.info()

print("\n--- DESCRIPTIVE STATISTICS ---")
print(train.describe().T)

print("\n--- MISSING VALUES ---")
print("Train:", train.isnull().sum().sum())
print("Test:", test.isnull().sum().sum())

print("\n--- DUPLICATED ROWS ---")
print("Train:", train.duplicated().sum())
print("Test:", test.duplicated().sum())

print("\n--- NUMBER OF ENGINES ---")
print("Train:", train["engine_id"].nunique())
print("Test:", test["engine_id"].nunique())


# ============================================================
# 4. TARGET ENGINEERING - RUL
# ============================================================

train["RUL"] = (
    train.groupby("engine_id")["cycle"]
    .transform("max")
    - train["cycle"]
)

print("\n--- RUL VALUES ---")

print(
    train[["engine_id", "cycle", "RUL"]].head()
)


# ============================================================
# 5. EXPLORATORY DATA ANALYSIS
# ============================================================

# ------------------------------------------------------------
# 5.1 Engine Lifetime Distribution
# ------------------------------------------------------------

engine_lifetime = (
    train.groupby("engine_id")["cycle"].max()
)

print("\n--- ENGINE LIFETIME STATISTICS ---")
print(engine_lifetime.describe())

plt.figure(figsize=(10, 5))

plt.hist(
    engine_lifetime,
    bins=20,
    edgecolor="black"
)

plt.xlabel("Engine Lifetime")
plt.ylabel("Number of Engines")
plt.title("Engine Lifetime Distribution")
plt.grid(alpha=0.2)
plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# 5.2 Engine Lifetime Boxplot
# ------------------------------------------------------------

plt.figure(figsize=(10, 3))

sns.boxplot(x=engine_lifetime)

plt.xlabel("Engine Lifetime")
plt.title("Engine Lifetime Boxplot")
plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# 5.3 Sensor Distributions
# ------------------------------------------------------------

train[sensor_columns].hist(
    figsize=(20, 16),
    bins=30,
    edgecolor="black"
)

plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# 5.4 Sensor Variance
# ------------------------------------------------------------

sensor_variance = train[sensor_columns].var()

print("\n--- SENSOR VARIANCE ---")
print(sensor_variance.sort_values())


# ------------------------------------------------------------
# 5.5 Constant Features
# ------------------------------------------------------------

constant_columns = [
    col for col in columns
    if train[col].nunique() == 1
]

print("\n--- CONSTANT COLUMNS ---")
print(constant_columns)


# ------------------------------------------------------------
# 5.6 Time Series Sensor Analysis
# ------------------------------------------------------------

engine_1 = train[
    train["engine_id"] == 1
].copy()

fig, axes = plt.subplots(
    5, 5,
    figsize=(20, 16)
)

axes = axes.flatten()

for i, sensor in enumerate(sensor_columns):

    axes[i].plot(
        engine_1["cycle"],
        engine_1[sensor]
    )

    axes[i].set_title(sensor)
    axes[i].set_xlabel("Cycle")
    axes[i].grid()

for i in range(len(sensor_columns), len(axes)):
    axes[i].axis("off")

plt.tight_layout()
plt.show()


# ============================================================
# 6. CORRELATION ANALYSIS
# ============================================================

# ------------------------------------------------------------
# 6.1 Covariance
# ------------------------------------------------------------

print("\n--- COVARIANCE ---")

print(
    train[
        ["sensor_2", "sensor_3", "RUL"]
    ].cov()
)


# ------------------------------------------------------------
# 6.2 Active Sensors
# ------------------------------------------------------------

active_sensors = [
    col for col in sensor_columns
    if train[col].nunique() > 1
]


# ------------------------------------------------------------
# 6.3 RUL Correlation
# ------------------------------------------------------------

rul_corr = train[active_sensors].corrwith(
    train["RUL"]
)

print("\n--- RUL CORRELATION ---")

print(
    rul_corr.sort_values(
        key=abs,
        ascending=False
    )
)


# ------------------------------------------------------------
# 6.4 Correlation Matrix
# ------------------------------------------------------------

analysis_columns = active_sensors + ["RUL"]

corr_matrix = train[analysis_columns].corr()

plt.figure(figsize=(16, 12))

sns.heatmap(
    corr_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1
)

plt.title("Sensor Correlation Matrix")
plt.tight_layout()
plt.show()


# ============================================================
# 7. FEATURE SELECTION
# ============================================================

selected_sensors = [
    "sensor_2",
    "sensor_3",
    "sensor_4",
    "sensor_7",
    "sensor_8",
    "sensor_9",
    "sensor_11",
    "sensor_12",
    "sensor_13",
    "sensor_14",
    "sensor_15",
    "sensor_17",
    "sensor_20",
    "sensor_21"
]

print("\n--- SELECTED SENSORS ---")
print(selected_sensors)

print("Number of selected sensors:",
      len(selected_sensors))


# ============================================================
# 8. FEATURE ENGINEERING
# ============================================================

WINDOW_SIZE = 10


def create_features(df, sensors, window=10):

    df = df.copy()

    df = df.sort_values(
        ["engine_id", "cycle"]
    ).reset_index(drop=True)

    for sensor in sensors:

        grouped = df.groupby("engine_id")[sensor]

        # Moving Average
        df[f"{sensor}_mean"] = grouped.transform(
            lambda x: x.rolling(
                window=window,
                min_periods=1
            ).mean()
        )

        # Rolling Standard Deviation
        df[f"{sensor}_std"] = grouped.transform(
            lambda x: x.rolling(
                window=window,
                min_periods=2
            ).std()
        )

        # Lag Feature
        df[f"{sensor}_lag"] = grouped.shift(1)

        # Delta Feature
        df[f"{sensor}_delta"] = grouped.diff(window)

    return df


# Apply feature engineering to train data

train_fe = create_features(
    train,
    selected_sensors,
    window=WINDOW_SIZE
)

# Apply feature engineering to test data

test_fe = create_features(
    test,
    selected_sensors,
    window=WINDOW_SIZE
)

print("\n--- FEATURE ENGINEERING SHAPES ---")

print("Original train:", train.shape)
print("Original test:", test.shape)

print("Engineered train:", train_fe.shape)
print("Engineered test:", test_fe.shape)


# ============================================================
# 9. FEATURE INSPECTION
# ============================================================

# ------------------------------------------------------------
# 9.1 Inspect Generated Features
# ------------------------------------------------------------

engine_1_fe = train_fe[
    train_fe["engine_id"] == 1
]

features_to_plot = [
    "sensor_11",
    "sensor_11_mean",
    "sensor_11_std",
    "sensor_11_lag",
    "sensor_11_delta",
    "RUL"
]

fig, axes = plt.subplots(
    len(features_to_plot),
    1,
    figsize=(14, 16),
    sharex=True
)

for ax, feature in zip(axes, features_to_plot):

    ax.plot(
        engine_1_fe["cycle"],
        engine_1_fe[feature]
    )

    ax.set_title(feature)
    ax.grid()

plt.xlabel("Cycle")
plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# 9.2 Raw Sensor vs Moving Average
# ------------------------------------------------------------

plt.figure(figsize=(14, 6))

plt.plot(
    engine_1_fe["cycle"],
    engine_1_fe["sensor_11"],
    alpha=0.5,
    label="Raw Sensor"
)

plt.plot(
    engine_1_fe["cycle"],
    engine_1_fe["sensor_11_mean"],
    color="red",
    linewidth=2,
    label="Moving Average"
)

plt.xlabel("Cycle")
plt.ylabel("Sensor 11")
plt.title("Raw Sensor vs Moving Average")
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# 9.3 Missing Values After Feature Engineering
# ------------------------------------------------------------

missing = train_fe.isnull().sum()

print("\n--- GENERATED MISSING VALUES ---")
print(missing[missing > 0])


# ------------------------------------------------------------
# 9.4 Feature Column Names
# ------------------------------------------------------------

raw_features = selected_sensors.copy()

engineered_features = [
    f"{sensor}_{suffix}"
    for sensor in selected_sensors
    for suffix in ["mean", "std", "lag", "delta"]
]

all_features = raw_features + engineered_features

print("\n--- FEATURE COUNTS ---")

print("Raw features:", len(raw_features))
print("Engineered features:", len(engineered_features))
print("Total features:", len(all_features))


# ------------------------------------------------------------
# 9.5 Generated Feature Correlation
# ------------------------------------------------------------

feature_corr = (
    train_fe[all_features]
    .corrwith(train_fe["RUL"])
    .sort_values(
        key=abs,
        ascending=False
    )
)

print("\n--- TOP 20 FEATURE CORRELATIONS ---")
print(feature_corr.head(20))


# ============================================================
# 10. FINAL DATA SUMMARY
# ============================================================

print("\n--- FINAL DATA SUMMARY ---")

print("Train engines:", train_fe["engine_id"].nunique())
print("Test engines:", test_fe["engine_id"].nunique())

print("Train rows:", len(train_fe))
print("Test rows:", len(test_fe))

print("Raw features:", len(raw_features))
print("Engineered features:", len(engineered_features))
print("Total candidate features:", len(all_features))

print("\nData preparation completed.")


# ============================================================
# 11. TRAIN - VALIDATION SPLIT
# NEXT LESSON
# ============================================================
engine_ids = train["engine_id"].unique()

train_ids, val_ids = train_test_split(
    engine_ids,
    test_size=0.20,
    random_state=42
)

train_df = train[
    train["engine_id"].isin(train_ids)
].copy()

val_df = train[
    train["engine_id"].isin(val_ids)
].copy()

print("Training engines:", len(train_ids))
print("Validation engines:", len(val_ids))

print("Training shape:", train_df.shape)
print("Validation shape:", val_df.shape)

X_train = train_df[selected_sensors]
y_train = train_df["RUL"]

X_val = val_df[selected_sensors]
y_val = val_df["RUL"]

print("X_train:", X_train.shape)
print("y_train:", y_train.shape)

print("X_val:", X_val.shape)
print("y_val:", y_val.shape)

# ============================================================
# 12. FEATURE SCALING
# NEXT LESSON
# ============================================================
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_val_scaled = scaler.transform(X_val)

print(X_train_scaled[:5])

print("Before scaling:")
print(X_train.mean())

print("\nAfter scaling:")
print(X_train_scaled.mean(axis=0))

print("\nStandard deviations:")
print(X_train_scaled.std(axis=0))

# ============================================================
# 13. MODEL TRAINING
# NEXT LESSON
# ============================================================
model = LinearRegression()

model.fit(
    X_train_scaled,
    y_train
)

print("Model training completed.")

coefficients = pd.DataFrame({
    "Sensor": selected_sensors,
    "Weight": model.coef_
})

print(coefficients)

print("Bias:", model.intercept_)

plt.figure(figsize=(12, 6))

sns.barplot(
    data=coefficients,
    x="Weight",
    y="Sensor"
)

plt.axvline(0, color="black")
plt.title("Linear Regression Weights")
plt.grid(axis="x")
plt.tight_layout()
plt.show()


# ============================================================
# 14. MODEL PREDICTION
# ============================================================

y_train_pred = model.predict(X_train_scaled)

y_val_pred = model.predict(X_val_scaled)

results = pd.DataFrame({
    "Actual_RUL": y_val.to_numpy(),
    "Predicted_RUL": y_val_pred
})

results["Error"] = (
    results["Actual_RUL"]
    - results["Predicted_RUL"]
)

print(results.head(20))


# ============================================================
# 15. MODEL EVALUATION
# ============================================================

def evaluate_model(y_true, y_pred):

    mae = mean_absolute_error(y_true, y_pred)

    mse = mean_squared_error(y_true, y_pred)

    rmse = np.sqrt(mse)

    r2 = r2_score(y_true, y_pred)

    print(f"MAE  : {mae:.4f}")
    print(f"MSE  : {mse:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print(f"R2   : {r2:.4f}")


print("\n--- TRAINING PERFORMANCE ---")

evaluate_model(
    y_train,
    y_train_pred
)

print("\n--- VALIDATION PERFORMANCE ---")

evaluate_model(
    y_val,
    y_val_pred
)

# ============================================================
# 16. BASELINE MODEL
# ============================================================

mean_lifetime = (
    train_df.groupby("engine_id")["cycle"]
    .max()
    .mean()
)

baseline_pred = np.maximum(
    mean_lifetime - val_df["cycle"],
    0
)

print("Mean lifetime:", mean_lifetime)

print("\n--- BASELINE PERFORMANCE ---")

evaluate_model(
    y_val,
    baseline_pred
)

# ============================================================
# 17. ACTUAL VS PREDICTED
# ============================================================

plt.figure(figsize=(8, 8))

plt.scatter(
    y_val,
    y_val_pred,
    alpha=0.25
)

min_value = min(y_val.min(), y_val_pred.min())
max_value = max(y_val.max(), y_val_pred.max())

plt.plot(
    [min_value, max_value],
    [min_value, max_value],
    color="red",
    linestyle="--",
    label="Perfect Prediction"
)

plt.xlabel("Actual RUL")
plt.ylabel("Predicted RUL")
plt.title("Actual vs Predicted RUL")
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()

# ============================================================
# 18. SINGLE ENGINE PREDICTION
# ============================================================

val_results = val_df[
    ["engine_id", "cycle", "RUL"]
].copy()

val_results["Predicted_RUL"] = y_val_pred

engine_id = val_ids[0]

engine_result = val_results[
    val_results["engine_id"] == engine_id
].sort_values("cycle")

plt.figure(figsize=(14, 6))

plt.plot(
    engine_result["cycle"],
    engine_result["RUL"],
    color="black",
    linewidth=2,
    label="Actual RUL"
)

plt.plot(
    engine_result["cycle"],
    engine_result["Predicted_RUL"],
    color="red",
    alpha=0.8,
    label="Predicted RUL"
)

plt.xlabel("Cycle")
plt.ylabel("Remaining Useful Life")
plt.title(f"RUL Prediction - Engine {engine_id}")
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()

features_with_cycle = selected_sensors + ["cycle"]

# ============================================================
# 19. FEATURE SETS
# ============================================================

feature_sets = {
    "Raw": selected_sensors,

    "Raw + Cycle": (
        selected_sensors + ["cycle"]
    ),

    "Engineered + Cycle": (
        all_features + ["cycle"]
    )
}

for name, features in feature_sets.items():

    print(name, ":", len(features))

# ============================================================
# 20. ENGINEERED DATA SPLIT
# ============================================================

train_model = train_fe[
    train_fe["engine_id"].isin(train_ids)
].copy()

val_model = train_fe[
    train_fe["engine_id"].isin(val_ids)
].copy()

y_train_model = train_model["RUL"]

y_val_model = val_model["RUL"]

print(train_model.shape)
print(val_model.shape)

SimpleImputer(strategy="median")

# ============================================================
# 21. MODEL DEFINITIONS
# ============================================================

models = {

    "Linear Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ]),

    "Ridge Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=10))
    ]),

    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(
            n_estimators=100,
            max_depth=15,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1
        ))
    ]),

    "XGBoost": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", XGBRegressor(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1
        ))
    ])
}

# ============================================================
# 22. MODEL EXPERIMENTS
# ============================================================

from sklearn.base import clone

experiments = [
    ("Linear Regression", "Raw"),
    ("Linear Regression", "Raw + Cycle"),
    ("Linear Regression", "Engineered + Cycle"),
    ("Ridge Regression", "Engineered + Cycle"),
    ("Random Forest", "Raw + Cycle"),
    ("Random Forest", "Engineered + Cycle"),
    ("XGBoost", "Raw + Cycle"),
    ("XGBoost", "Engineered + Cycle")
]

experiment_results = []

trained_models = {}

for model_name, feature_name in experiments:

    print(f"\nTraining: {model_name} - {feature_name}")

    features = feature_sets[feature_name]

    X_tr = train_model[features]
    X_va = val_model[features]

    current_model = clone(models[model_name])

    # Model training
    current_model.fit(X_tr, y_train_model)

    # Prediction
    train_pred = current_model.predict(X_tr)
    val_pred = current_model.predict(X_va)

    # Physically valid predictions
    train_pred = np.maximum(train_pred, 0)
    val_pred = np.maximum(val_pred, 0)

    # Performance metrics
    train_rmse = np.sqrt(
        mean_squared_error(y_train_model, train_pred)
    )

    val_rmse = np.sqrt(
        mean_squared_error(y_val_model, val_pred)
    )

    val_mae = mean_absolute_error(
        y_val_model, val_pred
    )

    val_r2 = r2_score(
        y_val_model, val_pred
    )

    experiment_results.append({
        "Model": model_name,
        "Features": feature_name,
        "Feature_Count": len(features),
        "Train_RMSE": train_rmse,
        "Val_RMSE": val_rmse,
        "Val_MAE": val_mae,
        "Val_R2": val_r2
    })

    trained_models[(model_name, feature_name)] = (
        current_model
    )

    print(f"Train RMSE: {train_rmse:.4f}")
    print(f"Val RMSE:   {val_rmse:.4f}")
    print(f"Val MAE:    {val_mae:.4f}")
    print(f"Val R2:     {val_r2:.4f}")


results_df = pd.DataFrame(experiment_results)

results_df = results_df.sort_values(
    "Val_RMSE"
).reset_index(drop=True)

print("\n--- MODEL COMPARISON ---")

print(results_df.to_string(index=False))

# ============================================================
# 23. MODEL COMPARISON PLOT
# ============================================================

results_df["Experiment"] = (
    results_df["Model"]
    + " | "
    + results_df["Features"]
)

plt.figure(figsize=(14, 7))

sns.barplot(
    data=results_df,
    x="Val_RMSE",
    y="Experiment",
    color="steelblue"
)

plt.xlabel("Validation RMSE")
plt.ylabel("Model")
plt.title("Model Performance Comparison")
plt.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.show()

# ============================================================
# 24. BEST MODEL SELECTION
# ============================================================

best_row = results_df.iloc[0]

best_model_name = best_row["Model"]

best_feature_name = best_row["Features"]

best_model = trained_models[
    (best_model_name, best_feature_name)
]

best_features = feature_sets[best_feature_name]

best_val_pred = best_model.predict(
    val_model[best_features]
)

best_val_pred = np.maximum(
    best_val_pred, 0
)

print("\n--- BEST MODEL ---")

print("Model:", best_model_name)
print("Features:", best_feature_name)

evaluate_model(
    y_val_model,
    best_val_pred
)
# ============================================================
# 25. ENGINE 84 COMPARISON
# ============================================================

comparison = val_model[
    ["engine_id", "cycle", "RUL"]
].copy()

comparison["Linear_Regression"] = (
    np.maximum(y_val_pred, 0)
)

comparison["Best_Model"] = best_val_pred

engine_result = comparison[
    comparison["engine_id"] == 84
].sort_values("cycle")

plt.figure(figsize=(15, 6))

plt.plot(
    engine_result["cycle"],
    engine_result["RUL"],
    color="black",
    linewidth=2,
    label="Actual RUL"
)

plt.plot(
    engine_result["cycle"],
    engine_result["Linear_Regression"],
    color="red",
    alpha=0.7,
    label="Original Linear Regression"
)

plt.plot(
    engine_result["cycle"],
    engine_result["Best_Model"],
    color="blue",
    linewidth=2,
    label=best_model_name
)

plt.xlabel("Cycle")
plt.ylabel("Remaining Useful Life")
plt.title("Engine 84 - Model Comparison")
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()


# ============================================================
# 26. ADVANCED FEATURE ENGINEERING
# ============================================================

def create_degradation_features(
    df, sensors, span=10, baseline_window=10
):

    df = df.copy()

    df = df.sort_values(
        ["engine_id", "cycle"]
    ).reset_index(drop=True)

    for sensor in sensors:

        grouped = df.groupby("engine_id")[sensor]

        # Exponential Moving Average
        df[f"{sensor}_ema"] = grouped.transform(
            lambda x: x.ewm(
                span=span,
                adjust=False
            ).mean()
        )

        # Initial baseline
        df[f"{sensor}_baseline"] = grouped.transform(
            lambda x: x.expanding()
            .mean()
            .shift(0)
            .where(
                np.arange(len(x)) < baseline_window
            )
            .ffill()
        )

        # Degradation relative to baseline
        df[f"{sensor}_degradation"] = (
            df[f"{sensor}_ema"]
            - df[f"{sensor}_baseline"]
        )

    return df


train_advanced = create_degradation_features(
    train,
    selected_sensors
)

test_advanced = create_degradation_features(
    test,
    selected_sensors
)

print(train_advanced.shape)
print(test_advanced.shape)

engine_84 = train_advanced[
    train_advanced["engine_id"] == 84
]

plt.figure(figsize=(14, 6))

plt.plot(
    engine_84["cycle"],
    engine_84["sensor_11_degradation"],
    color="blue",
    label="Sensor 11 Degradation"
)

plt.axhline(
    0,
    color="black",
    linestyle="--"
)

plt.xlabel("Cycle")
plt.ylabel("Deviation from Baseline")
plt.title("Engine 84 - Degradation Feature")
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()

# ============================================================
# 27. ADVANCED FEATURE SETS
# ============================================================

ema_features = [
    f"{sensor}_ema"
    for sensor in selected_sensors
]

degradation_features = [
    f"{sensor}_degradation"
    for sensor in selected_sensors
]

baseline_features = [
    f"{sensor}_baseline"
    for sensor in selected_sensors
]

advanced_feature_sets = {

    "Raw + Cycle":
        selected_sensors + ["cycle"],

    "EMA + Cycle":
        ema_features + ["cycle"],

    "Degradation + Cycle":
        degradation_features + ["cycle"],

    "EMA + Degradation + Cycle":
        ema_features
        + degradation_features
        + ["cycle"],

    "Raw + EMA + Degradation + Cycle":
        selected_sensors
        + ema_features
        + degradation_features
        + ["cycle"],

    "EMA + Degradation + Baseline + Cycle":
        ema_features
        + degradation_features
        + baseline_features
        + ["cycle"]
}
# ============================================================
# 28. ADVANCED XGBOOST EXPERIMENTS
# ============================================================

from sklearn.base import clone

train_adv = train_advanced[
    train_advanced["engine_id"].isin(train_ids)
].copy()

val_adv = train_advanced[
    train_advanced["engine_id"].isin(val_ids)
].copy()

y_tr = train_adv["RUL"]
y_va = val_adv["RUL"]

advanced_results = []

advanced_models = {}

for name, features in advanced_feature_sets.items():

    current_model = clone(models["XGBoost"])

    current_model.fit(
        train_adv[features],
        y_tr
    )

    train_pred = np.maximum(
        current_model.predict(train_adv[features]),
        0
    )

    val_pred = np.maximum(
        current_model.predict(val_adv[features]),
        0
    )

    train_rmse = np.sqrt(
        mean_squared_error(y_tr, train_pred)
    )

    val_rmse = np.sqrt(
        mean_squared_error(y_va, val_pred)
    )

    val_mae = mean_absolute_error(
        y_va,
        val_pred
    )

    advanced_results.append({
        "Features": name,
        "Feature_Count": len(features),
        "Train_RMSE": train_rmse,
        "Val_RMSE": val_rmse,
        "Val_MAE": val_mae,
        "Val_R2": r2_score(y_va, val_pred)
    })

    advanced_models[name] = current_model

    print(f"\n{name}")
    print(f"Train RMSE: {train_rmse:.4f}")
    print(f"Val RMSE: {val_rmse:.4f}")


advanced_results_df = pd.DataFrame(
    advanced_results
).sort_values(
    "Val_RMSE"
).reset_index(drop=True)

print("\n--- ADVANCED MODEL RESULTS ---")

print(
    advanced_results_df.to_string(index=False)
)
# ============================================================
# 29. HYPERPARAMETER OPTIMIZATION
# ============================================================

from sklearn.model_selection import (
    GroupKFold,
    RandomizedSearchCV
)

# Determine the best feature set
best_adv_name = advanced_results_df.iloc[0]["Features"]

best_adv_features = advanced_feature_sets[
    best_adv_name
]

X_search = train_adv[best_adv_features]

y_search = train_adv["RUL"]

groups = train_adv["engine_id"]

cv = GroupKFold(n_splits=5)

param_distributions = {

    "n_estimators": [200, 400, 600],

    "max_depth": [2, 3, 4, 6],

    "learning_rate": [0.01, 0.03, 0.05, 0.1],

    "min_child_weight": [1, 3, 5, 10],

    "subsample": [0.6, 0.8, 1.0],

    "colsample_bytree": [0.6, 0.8, 1.0],

    "reg_alpha": [0, 0.1, 1, 5],

    "reg_lambda": [1, 5, 10, 20]
}

search_model = XGBRegressor(
    objective="reg:squarederror",
    tree_method="hist",
    random_state=42,
    n_jobs=1
)

search = RandomizedSearchCV(

    estimator=search_model,

    param_distributions=param_distributions,

    n_iter=30,

    scoring="neg_root_mean_squared_error",

    cv=cv,

    verbose=2,

    random_state=42,

    n_jobs=-1
)

search.fit(
    X_search,
    y_search,
    groups=groups
)

print("\n--- BEST PARAMETERS ---")
print(search.best_params_)

print("\nBest CV RMSE:")
print(-search.best_score_)
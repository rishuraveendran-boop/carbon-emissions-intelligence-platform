# ============================================================
# SGD LINEAR REGRESSION
# CO2 EMISSIONS PER CAPITA PREDICTION
# ============================================================

# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDRegressor
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

from sklearn.exceptions import ConvergenceWarning


# Ignore convergence warnings because we are
# intentionally training one epoch at a time
warnings.filterwarnings(
    "ignore",
    category=ConvergenceWarning
)

np.random.seed(42)

plt.rcParams["figure.dpi"] = 100


# ============================================================
# 2. LOAD CLEANED DATASET
# ============================================================

# Your cleaned/preprocessed dataset
FILE_PATH = "cleaned_data/world_bank_cleaned.csv"

df = pd.read_csv(FILE_PATH)

print("\n" + "=" * 60)
print("DATASET LOADED")
print("=" * 60)

print("Shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())


# ============================================================
# 3. IDENTIFY DATA FORMAT
# ============================================================

# Your original dataset is wide format:
#
# Country | Code | Indicator | 1970 | 1971 | 1972 | ...
#
# We need to convert it into:
#
# Country | Year | CO2_per_capita
#
# before creating lag features.


# Possible country column names
country_candidates = [
    "Country Name",
    "Country",
    "Entity"
]

country_col = None

for col in country_candidates:
    if col in df.columns:
        country_col = col
        break

if country_col is None:
    raise ValueError(
        "Could not find country column. "
        "Check your dataset column names."
    )

print("\nCountry column:", country_col)


# ------------------------------------------------------------
# Find year columns
# ------------------------------------------------------------

year_columns = []

for col in df.columns:

    try:
        year = int(str(col))

        if 1900 <= year <= 2100:
            year_columns.append(col)

    except:
        pass


# ============================================================
# 4. CONVERT WIDE FORMAT TO LONG FORMAT
# ============================================================

if len(year_columns) > 0:

    print("\nDataset detected as WIDE format.")

    # Keep only country and yearly values
    df_long = df.melt(
        id_vars=[country_col],
        value_vars=year_columns,
        var_name="Year",
        value_name="CO2_per_capita"
    )

else:

    print("\nDataset detected as LONG format.")

    df_long = df.copy()

    # Find year column
    if "Year" not in df_long.columns:
        raise ValueError(
            "Could not find Year column in your dataset."
        )

    # Find CO2 target column
    target_candidates = [
        "CO2_per_capita",
        "Annual CO₂ emissions",
        "Annual CO2 emissions",
        "CO2",
        "co2_per_capita"
    ]

    target_col = None

    for col in target_candidates:
        if col in df_long.columns:
            target_col = col
            break

    if target_col is None:
        raise ValueError(
            "Could not identify the CO2 target column."
        )

    if target_col != "CO2_per_capita":
        df_long = df_long.rename(
            columns={
                target_col: "CO2_per_capita"
            }
        )


# ============================================================
# 5. CLEAN LONG-FORM DATA
# ============================================================

print("\n" + "=" * 60)
print("PREPARING LONG-FORM DATA")
print("=" * 60)

# Convert Year to numeric
df_long["Year"] = pd.to_numeric(
    df_long["Year"],
    errors="coerce"
)

# Convert CO2 values to numeric
df_long["CO2_per_capita"] = pd.to_numeric(
    df_long["CO2_per_capita"],
    errors="coerce"
)

# Remove missing values
df_long = df_long.dropna(
    subset=[
        country_col,
        "Year",
        "CO2_per_capita"
    ]
)

# Convert Year to integer
df_long["Year"] = df_long["Year"].astype(int)

# Sort country and year
df_long = df_long.sort_values(
    [country_col, "Year"]
).reset_index(drop=True)

print("Long-format shape:", df_long.shape)

print("\nLong-format data:")
print(df_long.head(10))


# ============================================================
# 6. CREATE HISTORICAL FEATURES
# ============================================================

print("\n" + "=" * 60)
print("CREATING FEATURES")
print("=" * 60)

# Previous year's CO2
df_long["CO2_Lag1"] = (
    df_long
    .groupby(country_col)["CO2_per_capita"]
    .shift(1)
)

# CO2 from two years ago
df_long["CO2_Lag2"] = (
    df_long
    .groupby(country_col)["CO2_per_capita"]
    .shift(2)
)

# CO2 from three years ago
df_long["CO2_Lag3"] = (
    df_long
    .groupby(country_col)["CO2_per_capita"]
    .shift(3)
)

# Three-year moving average
#
# shift(1) is important.
# It prevents the current year's CO2 value
# from being used to predict itself.

df_long["CO2_MA3"] = (
    df_long
    .groupby(country_col)["CO2_per_capita"]
    .transform(
        lambda x:
        x.shift(1)
        .rolling(3)
        .mean()
    )
)


# ============================================================
# 7. REMOVE ROWS WITH INSUFFICIENT HISTORY
# ============================================================

df_long = df_long.dropna(
    subset=[
        "CO2_Lag1",
        "CO2_Lag2",
        "CO2_Lag3",
        "CO2_MA3"
    ]
).reset_index(drop=True)

print("\nData after feature engineering:")
print(df_long.head())

print("\nFinal shape:", df_long.shape)


# ============================================================
# 8. DEFINE FEATURES AND TARGET
# ============================================================

FEATURES = [
    "Year",
    "CO2_Lag1",
    "CO2_Lag2",
    "CO2_Lag3",
    "CO2_MA3"
]

TARGET = "CO2_per_capita"

X = df_long[FEATURES]

y = df_long[TARGET]


print("\n" + "=" * 60)
print("FEATURES AND TARGET")
print("=" * 60)

print("\nFeatures:")
print(FEATURES)

print("\nTarget:")
print(TARGET)

print("\nX shape:", X.shape)
print("y shape:", y.shape)


# ============================================================
# 9. TRAIN-TEST SPLIT
# ============================================================

# Since this is historical data, we don't randomly shuffle it.
#
# We train on earlier years and test on later years.
#
# Training:
#       up to 2010
#
# Testing:
#       after 2010

TRAIN_END_YEAR = 2010

train_data = df_long[
    df_long["Year"] <= TRAIN_END_YEAR
]

test_data = df_long[
    df_long["Year"] > TRAIN_END_YEAR
]


X_train = train_data[FEATURES]

y_train = train_data[TARGET]

X_test = test_data[FEATURES]

y_test = test_data[TARGET]


print("\n" + "=" * 60)
print("TRAIN-TEST SPLIT")
print("=" * 60)

print("\nTraining period:")
print(
    train_data["Year"].min(),
    "to",
    train_data["Year"].max()
)

print("\nTesting period:")
print(
    test_data["Year"].min(),
    "to",
    test_data["Year"].max()
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# ============================================================
# 10. FEATURE SCALING
# ============================================================

print("\n" + "=" * 60)
print("FEATURE SCALING")
print("=" * 60)

scaler = StandardScaler()

# IMPORTANT:
# Fit scaler only on training data
X_train_scaled = scaler.fit_transform(
    X_train
)

# Apply same scaler to test data
X_test_scaled = scaler.transform(
    X_test
)

print("Feature scaling completed.")


# ============================================================
# 11. TRAIN LINEAR REGRESSION USING SGD
# ============================================================

print("\n" + "=" * 60)
print("SGD LINEAR REGRESSION")
print("=" * 60)

learning_rate = 0.0001

n_epochs = 40


model = SGDRegressor(
    learning_rate="constant",
    eta0=learning_rate,
    max_iter=1,
    warm_start=True,
    random_state=42
)


# Store training loss after every epoch
train_loss_curve = []


# ------------------------------------------------------------
# Epoch loop
# ------------------------------------------------------------

for epoch in range(n_epochs):

    # Train one epoch
    model.fit(
        X_train_scaled,
        y_train
    )

    # Prediction on training data
    y_pred_epoch = model.predict(
        X_train_scaled
    )

    # Calculate MSE
    mse_epoch = mean_squared_error(
        y_train,
        y_pred_epoch
    )

    # Store loss
    train_loss_curve.append(
        mse_epoch
    )

    print(
        f"Epoch {epoch + 1:02d} | "
        f"Training MSE: {mse_epoch:.6f}"
    )


print("\nTraining completed.")


# ============================================================
# 12. CONVERGENCE / LOSS CURVE
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(
    range(1, n_epochs + 1),
    train_loss_curve,
    marker="o",
    markersize=3
)

plt.xlabel("Epoch")

plt.ylabel("Training MSE")

plt.title(
    "SGD Convergence: Loss vs Epoch"
)

plt.grid(alpha=0.3)

plt.tight_layout()

plt.show()


# ============================================================
# 13. PREDICT ON TEST DATA
# ============================================================

print("\n" + "=" * 60)
print("TEST DATA PREDICTION")
print("=" * 60)

y_pred = model.predict(
    X_test_scaled
)


# ------------------------------------------------------------
# Show first 10 predictions
# ------------------------------------------------------------

comparison = pd.DataFrame({
    "Country": test_data[country_col].values[:10],
    "Year": test_data["Year"].values[:10],
    "Actual": y_test.values[:10],
    "Predicted": np.round(
        y_pred[:10],
        4
    )
})

print("\nActual vs Predicted:")
print(comparison.to_string(index=False))


# ============================================================
# 14. MODEL EVALUATION
# ============================================================

print("\n" + "=" * 60)
print("MODEL EVALUATION")
print("=" * 60)


# Mean Squared Error
mse = mean_squared_error(
    y_test,
    y_pred
)


# Root Mean Squared Error
rmse = np.sqrt(mse)


# Mean Absolute Error
mae = mean_absolute_error(
    y_test,
    y_pred
)


# R2 Score
r2 = r2_score(
    y_test,
    y_pred
)


# Create metrics table
metrics_df = pd.DataFrame({
    "Metric": [
        "MSE",
        "RMSE",
        "MAE",
        "R2 Score"
    ],

    "Value": [
        round(mse, 6),
        round(rmse, 6),
        round(mae, 6),
        round(r2, 6)
    ]
})


print("\n")
print(metrics_df.to_string(index=False))


# ============================================================
# 15. ACTUAL VS PREDICTED GRAPH
# ============================================================

plt.figure(figsize=(7, 7))

plt.scatter(
    y_test,
    y_pred,
    alpha=0.35,
    s=15
)


# Perfect prediction line
min_value = min(
    y_test.min(),
    y_pred.min()
)

max_value = max(
    y_test.max(),
    y_pred.max()
)

plt.plot(
    [min_value, max_value],
    [min_value, max_value],
    linestyle="--",
    linewidth=1.5
)


plt.xlabel(
    "Actual CO₂ Emissions Per Capita"
)

plt.ylabel(
    "Predicted CO₂ Emissions Per Capita"
)

plt.title(
    "Actual vs Predicted CO₂ Emissions"
)

plt.grid(alpha=0.3)

plt.tight_layout()

plt.show()


# ============================================================
# 16. LEARNING RATE EXPERIMENT
# ============================================================

print("\n" + "=" * 60)
print("LEARNING RATE EXPERIMENT")
print("=" * 60)


learning_rates = [
    0.00001,
    0.0001,
    0.001,
    1.0
]


lr_results = []

plt.figure(figsize=(9, 6))


for lr in learning_rates:

    print(
        f"\nTesting learning rate: {lr}"
    )

    # New model for each learning rate
    m = SGDRegressor(
        learning_rate="constant",
        eta0=lr,
        max_iter=1,
        warm_start=True,
        random_state=42
    )

    losses = []


    # Train for 40 epochs
    for epoch in range(40):

        m.fit(
            X_train_scaled,
            y_train
        )

        prediction = m.predict(
            X_train_scaled
        )

        loss = mean_squared_error(
            y_train,
            prediction
        )

        losses.append(loss)


    # Check final loss
    final_loss = losses[-1]

    lr_results.append({
        "Learning Rate": lr,
        "Final Training MSE": final_loss
    })


    # Avoid plotting invalid/infinite values
    safe_losses = [
        loss if np.isfinite(loss)
        else np.nan
        for loss in losses
    ]


    plt.plot(
        range(1, 41),
        safe_losses,
        label=f"η = {lr}"
    )


    print(
        f"Final Training MSE: "
        f"{final_loss:.6f}"
    )


# Log scale makes large differences easier to see
plt.yscale("log")

plt.xlabel("Epoch")

plt.ylabel(
    "Training MSE (Log Scale)"
)

plt.title(
    "Loss vs Epoch for Different Learning Rates"
)

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.show()


# ============================================================
# 17. LEARNING RATE RESULTS TABLE
# ============================================================

lr_results_df = pd.DataFrame(
    lr_results
)


print("\n" + "=" * 60)
print("LEARNING RATE RESULTS")
print("=" * 60)

print(
    lr_results_df.to_string(index=False)
)


# ============================================================
# 18. FIND BEST LEARNING RATE
# ============================================================

valid_results = lr_results_df[
    np.isfinite(
        lr_results_df["Final Training MSE"]
    )
]

if len(valid_results) > 0:

    best_result = valid_results.loc[
        valid_results["Final Training MSE"].idxmin()
    ]

    print("\n" + "=" * 60)
    print("BEST LEARNING RATE")
    print("=" * 60)

    print(
        "Best Learning Rate:",
        best_result["Learning Rate"]
    )

    print(
        "Final Training MSE:",
        best_result["Final Training MSE"]
    )


# ============================================================
# 19. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("FINAL MODEL SUMMARY")
print("=" * 60)

print(
    f"Number of training samples: {len(X_train)}"
)

print(
    f"Number of testing samples: {len(X_test)}"
)

print(
    f"Number of features: {len(FEATURES)}"
)

print(
    f"Learning rate: {learning_rate}"
)

print(
    f"Number of epochs: {n_epochs}"
)

print(
    f"Final Training MSE: "
    f"{train_loss_curve[-1]:.6f}"
)

print(
    f"Test MSE: {mse:.6f}"
)

print(
    f"Test RMSE: {rmse:.6f}"
)

print(
    f"Test MAE: {mae:.6f}"
)

print(
    f"Test R2 Score: {r2:.6f}"
)

print("\nSGD Linear Regression completed successfully.")
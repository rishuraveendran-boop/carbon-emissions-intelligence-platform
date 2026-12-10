import os
import pandas as pd

# ======================================================
# Project Paths
# ======================================================

DATA_FOLDER = "."
OUTPUT_FOLDER = "cleaned_data"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ======================================================
# Function to detect World Bank header row
# ======================================================

def detect_header(file):

    with open(file, "r", encoding="utf-8") as f:

        for i, line in enumerate(f):

            if "Country Name" in line:
                return i

    return 0


# ======================================================
# Find all CSV files
# ======================================================

csv_files = [f for f in os.listdir(DATA_FOLDER) if f.endswith(".csv")]

print("=" * 80)
print(f"Found {len(csv_files)} CSV files")
print("=" * 80)


# ======================================================
# Process every dataset
# ======================================================

for file in csv_files:

    print("\n" + "=" * 80)
    print(f"Processing : {file}")
    print("=" * 80)

    # ==================================================
    # WORLD BANK DATASET
    # ==================================================

    if file.startswith("API_"):

        print("World Bank Dataset Detected")

        header_row = detect_header(file)

        print(f"Header detected at line : {header_row}")

        df = pd.read_csv(file, header=header_row)

        # Remove completely empty rows
        df.dropna(axis=0, how="all", inplace=True)

        # Remove completely empty columns
        df.dropna(axis=1, how="all", inplace=True)

        # Remove duplicates
        df.drop_duplicates(inplace=True)

        # Remove unnamed columns
        df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

        # Reset Index
        df.reset_index(drop=True, inplace=True)

        print("\nShape :", df.shape)

        print("\nColumns:")
        print(df.columns.tolist())

        print("\nData Types:")
        print(df.dtypes)

        print("\nMissing Values:")
        print(df.isnull().sum())

        print("\nFirst 5 Rows:")
        print(df.head())

        output = os.path.join(
            OUTPUT_FOLDER,
            "world_bank_cleaned.csv"
        )

        df.to_csv(output, index=False)

        print(f"\nSaved -> {output}")

    # ==================================================
    # GENERAL DATASETS
    # ==================================================

    else:

        print("General Dataset Detected")

        df = pd.read_csv(file)

        # Remove duplicates
        df.drop_duplicates(inplace=True)

        # Remove empty rows
        df.dropna(axis=0, how="all", inplace=True)

        # Remove empty columns
        df.dropna(axis=1, how="all", inplace=True)

        # Fill numerical missing values
        numeric_cols = df.select_dtypes(include=["number"]).columns

        for col in numeric_cols:
            df[col] = df[col].fillna(df[col].mean())

        # Fill categorical missing values
        categorical_cols = df.select_dtypes(include=["object"]).columns

        for col in categorical_cols:
            if not df[col].mode().empty:
                df[col] = df[col].fillna(df[col].mode()[0])

        df.reset_index(drop=True, inplace=True)

        print("\nShape :", df.shape)

        print("\nColumns:")
        print(df.columns.tolist())

        print("\nData Types:")
        print(df.dtypes)

        print("\nMissing Values:")
        print(df.isnull().sum())

        print("\nFirst 5 Rows:")
        print(df.head())

        output = os.path.join(
            OUTPUT_FOLDER,
            file.replace(".csv", "_cleaned.csv")
        )

        df.to_csv(output, index=False)

        print(f"\nSaved -> {output}")

print("\n" + "=" * 80)
print("PREPROCESSING COMPLETED SUCCESSFULLY")
print("=" * 80)
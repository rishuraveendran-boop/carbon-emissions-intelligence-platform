
import os
import pandas as pd

datasets = [
    "annual-co2-emissions-per-country.csv",
    "API_EN.GHG.CO2.PC.CE.AR5_DS2_en_csv_v2_34040.csv"
]

for file in datasets:

    print("\n" + "="*80)
    print(f"Dataset: {file}")
    print("="*80)

    # World Bank dataset needs the correct header row
    if file.startswith("API_"):
        df = pd.read_csv(file, header=4)  # Change if your header is on a different row
    else:
        df = pd.read_csv(file)

    print(df.info())
    print("\nShape:", df.shape)
    print("\nColumns:", df.columns.tolist())
    print("\nMissing Values:\n", df.isnull().sum())
    print("\nDuplicates:", df.duplicated().sum())
    print("\nFirst 5 Rows:\n", df.head())
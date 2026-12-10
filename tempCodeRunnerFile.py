import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# STEP 1: Load and reshape into country-by-year matrix
raw = pd.read_csv("annual-co2-emissions-per-country.csv")
pivot = raw.pivot_table(index="Entity", columns="Year", values="Annual CO₂ emissions")
pivot = pivot.dropna(axis=1, thresh=int(0.9 * len(pivot)))
pivot = pivot.dropna(axis=0, thresh=int(0.9 * pivot.shape[1]))
pivot = pivot.apply(lambda row: row.fillna(row.mean()), axis=1)

X = pivot.values                 # rows = countries, columns = years (features)
countries = pivot.index.values

# STEP 2-3: Mean and Std
mean = np.mean(X, axis=0)
std = np.std(X, axis=0)

# STEP 4: Standardize
X_standardized = (X - mean) / std

# STEP 5: Covariance matrix
n = X_standardized.shape[0]
covariance_matrix = (X_standardized.T @ X_standardized) / (n - 1)

# STEP 6-7: Eigen-decomposition + sort
eigenvalues, eigenvectors = np.linalg.eigh(covariance_matrix)
indices = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[indices]
eigenvectors = eigenvectors[:, indices]

# STEP 8-9: Explained + cumulative variance
explained_variance = (eigenvalues / np.sum(eigenvalues)) * 100
cumulative_variance = np.cumsum(explained_variance)

# STEP 10-11: Project onto top 2 PCs
selected_eigenvectors = eigenvectors[:, :2]
X_pca = X_standardized @ selected_eigenvectors

# STEP 12: Build DataFrame — replaced Malignant/Benign with emission-level groups
total_emissions = X.sum(axis=1)
high_emitter = np.where(total_emissions >= np.median(total_emissions), 1, 0)
pca_df = pd.DataFrame(X_pca, columns=["PC1", "PC2"])
pca_df["Country"] = countries
pca_df["Emission_Group"] = np.where(high_emitter == 0, "Lower Emitter", "Higher Emitter")

# STEP 13: Plot
plt.figure(figsize=(9, 7))
plt.scatter(X_pca[high_emitter == 0, 0], X_pca[high_emitter == 0, 1], label="Lower Emitter")
plt.scatter(X_pca[high_emitter == 1, 0], X_pca[high_emitter == 1, 1], label="Higher Emitter")
plt.xlabel(f"PC1 ({explained_variance[0]:.1f}% variance)")
plt.ylabel(f"PC2 ({explained_variance[1]:.1f}% variance)")
plt.title("Manual PCA - Annual CO2 Emissions by Country")
plt.legend()
plt.grid()
plt.show()
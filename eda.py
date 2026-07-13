import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------------------
# Exploratory Data Analysis (EDA)
# Project: Xylazine Dosage Safety Classification in Dogs
# ---------------------------------------------------------

# Set plotting style
sns.set_theme(style="whitegrid")

# Create output folders
os.makedirs("outputs/figures", exist_ok=True)
os.makedirs("outputs/reports", exist_ok=True)

# Load dataset
df = pd.read_csv("dataset/veterinary_pkpd_dataset_v2_5000.csv")

print("=" * 60)
print("Exploratory Data Analysis Started")
print("=" * 60)

# =========================================================
# DATASET OVERVIEW
# =========================================================

print("\nDataset Shape:", df.shape)
print("\nColumns:")
print(df.columns)

# =========================================================
# CLASS DISTRIBUTION
# =========================================================

print("\nGenerating Class Distribution...")

plt.figure(figsize=(6,5))

sns.countplot(
    x="Safe_Unsafe",
    data=df
)

plt.title("Distribution of Safe and Unsafe Cases")
plt.xlabel("Class")
plt.ylabel("Number of Dogs")

plt.savefig("outputs/figures/class_distribution.png")
plt.close()

# =========================================================
# BREED DISTRIBUTION
# =========================================================

print("Generating Breed Distribution...")

plt.figure(figsize=(10,5))

sns.countplot(
    x="Breed",
    data=df
)

plt.xticks(rotation=45)
plt.title("Breed Distribution")

plt.tight_layout()

plt.savefig("outputs/figures/breed_distribution.png")
plt.close()

# =========================================================
# AGE DISTRIBUTION
# =========================================================

print("Generating Age Distribution...")

plt.figure(figsize=(8,5))

sns.histplot(
    df["Age_years"],
    bins=20,
    kde=True
)

plt.title("Age Distribution")

plt.savefig("outputs/figures/age_distribution.png")
plt.close()

# =========================================================
# WEIGHT DISTRIBUTION
# =========================================================

print("Generating Weight Distribution...")

plt.figure(figsize=(8,5))

sns.histplot(
    df["Weight_kg"],
    bins=20,
    kde=True
)

plt.title("Weight Distribution")

plt.savefig("outputs/figures/weight_distribution.png")
plt.close()

# =========================================================
# PHARMACOKINETIC PARAMETER DISTRIBUTION
# =========================================================

print("Generating Clearance Distribution...")

plt.figure(figsize=(8,5))

sns.histplot(
    df["CL"],
    bins=20,
    kde=True
)

plt.title("Clearance (CL) Distribution")

plt.savefig("outputs/figures/CL_distribution.png")
plt.close()

# =========================================================
# CORRELATION HEATMAP
# =========================================================

print("Generating Correlation Heatmap...")

numeric_df = df.select_dtypes(include=["int64", "float64"])

plt.figure(figsize=(14,10))

sns.heatmap(
    numeric_df.corr(),
    cmap="coolwarm",
    annot=False
)

plt.title("Correlation Matrix")

plt.savefig("outputs/figures/correlation_heatmap.png")
plt.close()

# =========================================================
# OUTLIER DETECTION
# =========================================================

print("Generating Weight Boxplot...")

plt.figure(figsize=(6,5))

sns.boxplot(
    y=df["Weight_kg"]
)

plt.title("Weight Boxplot")

plt.savefig("outputs/figures/weight_boxplot.png")
plt.close()

# =========================================================
# TARGET CLASS BALANCE
# =========================================================

print("\n" + "=" * 60)
print("TARGET CLASS DISTRIBUTION")
print("=" * 60)

counts = df["Safe_Unsafe"].value_counts()

percentages = df["Safe_Unsafe"].value_counts(normalize=True) * 100

print("\nCounts")
print(counts)

print("\nPercentages")
print(percentages.round(2))

# =========================================================
# SAVE EDA REPORT
# =========================================================

print("\nSaving EDA Report...")

with open("outputs/reports/eda_report.txt", "w") as file:

    file.write("Exploratory Data Analysis Report\n")
    file.write("=" * 50)

    file.write("\n\nDataset Shape:\n")
    file.write(str(df.shape))

    file.write("\n\n")

    file.write("Missing Values:\n")
    file.write(str(df.isnull().sum()))

    file.write("\n\n")

    file.write("Summary Statistics:\n")
    file.write(str(df.describe()))

    file.write("\n\n")

    file.write("Target Class Counts:\n")
    file.write(str(counts))

    file.write("\n\n")

    file.write("Target Class Percentages:\n")
    file.write(str(percentages.round(2)))

print("\nEDA Completed Successfully!")

print("\nFigures saved in:")
print("outputs/figures/")

print("\nReport saved in:")
print("outputs/reports/")
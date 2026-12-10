

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Create output folder
output_folder = Path("analysis_outputs")
output_folder.mkdir(exist_ok=True)

# ============================================================
# UNIT 1: EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================

# 1. Load Dataset
df = pd.read_csv(
    "Indian_Road_Accident_Sample_1000_Persons_2020_2024.csv"
)

print("\n========== DATASET LOADING ==========")

# 2. Display first five records
print("\nFirst 5 Records:")
print(df.head())

# 3. Display last five records
print("\nLast 5 Records:")
print(df.tail())

# 4. Dataset shape
print("\nDataset Shape:")
print(df.shape)

# 5. Dataset information
print("\nDataset Information:")
df.info()

# 6. Descriptive summary
print("\nDataset Description:")
print(df.describe(include="all").T)

# 7. Data types
print("\nData Types:")
print(df.dtypes)

# 8. Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# 9. Duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# 10. Unique values
print("\nUnique Values:")
print(df.nunique())

# 11. Measurement scales
measurement_scales = pd.DataFrame({
    "Column": [
        "Age",
        "Year",
        "Accident Date",
        "Type of Accident",
        "Death or Alive",
        "Vehicle Type",
        "State",
        "Age Group"
    ],
    "Measurement Scale": [
        "Ratio",
        "Interval",
        "Temporal",
        "Nominal",
        "Nominal",
        "Nominal",
        "Nominal",
        "Ordinal"
    ]
})

print("\nMeasurement Scales:")
print(measurement_scales)

measurement_scales.to_csv(
    output_folder / "measurement_scales.csv",
    index=False
)


# ============================================================
# UNIT 2: DATA CLEANING AND TRANSFORMATION
# ============================================================

print("\n========== DATA CLEANING ==========")

# 12. Remove extra spaces from column names
df.columns = df.columns.str.strip()

# 13. Remove extra spaces from text columns
text_columns = [
    "Person Name",
    "Type of Accident",
    "Death or Alive",
    "Address",
    "Vehicle Type",
    "State"
]

for column in text_columns:
    df[column] = df[column].astype("string").str.strip()

# 14. Convert Age and Year to numeric
df["Age"] = pd.to_numeric(df["Age"], errors="coerce")
df["Year"] = pd.to_numeric(df["Year"], errors="coerce")

# 15. Convert Accident Date to datetime
df["Accident Date"] = pd.to_datetime(
    df["Accident Date"],
    errors="coerce"
)

# 16. Remove duplicate records
df = df.drop_duplicates()

# 17. Standardize outcome values
df["Death or Alive"] = df["Death or Alive"].str.title()

# 18. Handle invalid age values
df.loc[~df["Age"].between(0, 120), "Age"] = np.nan

# 19. Handle missing values
df["Age"] = df["Age"].fillna(df["Age"].median())

for column in text_columns:
    df[column] = df[column].fillna("Unknown")

# 20. Validate data
print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

print("\nDuplicates After Cleaning:")
print(df.duplicated().sum())

# Save cleaned dataset
df.to_csv(
    output_folder / "cleaned_accident_data.csv",
    index=False
)


# ============================================================
# FEATURE DERIVATION
# ============================================================

print("\n========== FEATURE DERIVATION ==========")

# 21. Extract month
df["Month"] = df["Accident Date"].dt.month

# 22. Extract month name
df["Month Name"] = df["Accident Date"].dt.month_name()

# 23. Extract day of week
df["Day of Week"] = df["Accident Date"].dt.day_name()

# 24. Extract quarter
df["Quarter"] = df["Accident Date"].dt.quarter

# 25. Create age groups
df["Age Group"] = pd.cut(
    df["Age"],
    bins=[0, 17, 29, 44, 59, 120],
    labels=["0-17", "18-29", "30-44", "45-59", "60+"],
    include_lowest=True
)

print("\nDerived Columns:")
print(df[[
    "Age",
    "Age Group",
    "Month",
    "Month Name",
    "Day of Week",
    "Quarter"
]].head())


# ============================================================
# FILTERING, SORTING AND SAMPLING
# ============================================================

print("\n========== FILTERING AND SORTING ==========")

# 26. Filter death records
death_records = df[df["Death or Alive"] == "Dead"]

print("\nDeath Records:")
print(death_records.head())

# 27. Filter alive records
alive_records = df[df["Death or Alive"] == "Alive"]

print("\nAlive Records:")
print(alive_records.head())

# 28. Filter records for year 2023
records_2023 = df[df["Year"] == 2023]

print("\nRecords for 2023:")
print(records_2023.head())

# 29. Sort records by age
sorted_data = df.sort_values(
    by="Age",
    ascending=False
)

print("\nRecords Sorted by Age:")
print(sorted_data.head())

# 30. Random sampling
random_sample = df.sample(
    n=min(100, len(df)),
    random_state=42
)

print("\nRandom Sample:")
print(random_sample.head())

random_sample.to_csv(
    output_folder / "random_sample.csv",
    index=False
)


# ============================================================
# UNIT 3: DESCRIPTIVE STATISTICS
# ============================================================

print("\n========== DESCRIPTIVE STATISTICS ==========")

# 31. Mean
print("\nMean Age:")
print(df["Age"].mean())

# 32. Median
print("\nMedian Age:")
print(df["Age"].median())

# 33. Mode
print("\nMode of Age:")
print(df["Age"].mode())

# 34. Range
age_range = df["Age"].max() - df["Age"].min()

print("\nAge Range:")
print(age_range)

# 35. Variance
print("\nAge Variance:")
print(df["Age"].var())

# 36. Standard Deviation
print("\nAge Standard Deviation:")
print(df["Age"].std())

# 37. Minimum and Maximum
print("\nMinimum Age:")
print(df["Age"].min())

print("\nMaximum Age:")
print(df["Age"].max())

# 38. Percentiles
print("\nAge Percentiles:")
print(df["Age"].quantile([0.10, 0.25, 0.50, 0.75, 0.90]))

# 39. Skewness
print("\nAge Skewness:")
print(df["Age"].skew())

# 40. Kurtosis
print("\nAge Kurtosis:")
print(df["Age"].kurt())

# 41. Complete descriptive statistics
numeric_columns = ["Age", "Year", "Month", "Quarter"]

descriptive_statistics = df[numeric_columns].describe().T

descriptive_statistics["Range"] = (
    df[numeric_columns].max() -
    df[numeric_columns].min()
)

descriptive_statistics["Variance"] = df[numeric_columns].var()

descriptive_statistics["Skewness"] = df[numeric_columns].skew()

descriptive_statistics["Kurtosis"] = df[numeric_columns].kurt()

print("\nComplete Descriptive Statistics:")
print(descriptive_statistics)

descriptive_statistics.to_csv(
    output_folder / "descriptive_statistics.csv"
)


# ============================================================
# IQR AND OUTLIER DETECTION
# ============================================================

print("\n========== OUTLIER DETECTION ==========")

Q1 = df["Age"].quantile(0.25)
Q3 = df["Age"].quantile(0.75)

IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)
print("Lower Limit:", lower_limit)
print("Upper Limit:", upper_limit)

outliers = df[
    (df["Age"] < lower_limit) |
    (df["Age"] > upper_limit)
]

print("\nOutlier Records:")
print(outliers)

outliers.to_csv(
    output_folder / "outlier_records.csv",
    index=False
)


# ============================================================
# GROUPING AND AGGREGATION
# ============================================================

print("\n========== GROUPING AND AGGREGATION ==========")

# 42. State-wise accident analysis
state_summary = df.groupby("State").agg(
    Total_Records=("State", "count"),
    Average_Age=("Age", "mean"),
    Minimum_Age=("Age", "min"),
    Maximum_Age=("Age", "max")
)

print("\nState-wise Summary:")
print(state_summary)

state_summary.to_csv(
    output_folder / "state_summary.csv"
)

# 43. Accident type analysis
accident_type_summary = df.groupby(
    "Type of Accident"
).agg(
    Total_Records=("Type of Accident", "count"),
    Average_Age=("Age", "mean")
)

print("\nAccident Type Summary:")
print(accident_type_summary)

accident_type_summary.to_csv(
    output_folder / "accident_type_summary.csv"
)

# 44. Year-wise analysis
year_summary = df.groupby("Year").size()

print("\nYear-wise Accident Records:")
print(year_summary)

year_summary.to_csv(
    output_folder / "year_summary.csv"
)

# 45. Group-wise transform
df["State Average Age"] = df.groupby(
    "State"
)["Age"].transform("mean")

df["Age Difference"] = (
    df["Age"] - df["State Average Age"]
)

print("\nGroup-wise Transform:")
print(df[[
    "State",
    "Age",
    "State Average Age",
    "Age Difference"
]].head())


# ============================================================
# PIVOT TABLE AND CROSS-TABULATION
# ============================================================

print("\n========== PIVOT TABLE AND CROSSTAB ==========")

# 46. Pivot table: State vs Year
pivot_table = pd.pivot_table(
    df,
    index="State",
    columns="Year",
    values="Person Name",
    aggfunc="count",
    fill_value=0
)

print("\nState vs Year Pivot Table:")
print(pivot_table)

pivot_table.to_csv(
    output_folder / "pivot_state_year.csv"
)

# 47. Cross-tabulation: Accident Type vs Outcome
cross_table = pd.crosstab(
    df["Type of Accident"],
    df["Death or Alive"]
)

print("\nAccident Type vs Outcome:")
print(cross_table)

cross_table.to_csv(
    output_folder / "crosstab_accident_outcome.csv"
)

# 48. Vehicle type vs outcome
vehicle_crosstab = pd.crosstab(
    df["Vehicle Type"],
    df["Death or Alive"],
    normalize="index"
)

print("\nVehicle Type vs Outcome Proportion:")
print(vehicle_crosstab)

vehicle_crosstab.to_csv(
    output_folder / "vehicle_outcome_crosstab.csv"
)


# ============================================================
# CONCAT, MERGE AND JOIN
# ============================================================

print("\n========== CONCAT, MERGE AND JOIN ==========")

# 49. CONCAT
mid = len(df) // 2

first_half = df.iloc[:mid]
second_half = df.iloc[mid:]

combined_data = pd.concat(
    [first_half, second_half],
    ignore_index=True
)

print("\nConcatenated Dataset Shape:")
print(combined_data.shape)

# 50. MERGE
state_lookup = pd.DataFrame({
    "State": df["State"].unique(),
    "State Code": range(1, df["State"].nunique() + 1)
})

merged_data = pd.merge(
    df,
    state_lookup,
    on="State",
    how="left"
)

print("\nMerged Dataset:")
print(merged_data.head())

# 51. JOIN
joined_data = df.join(
    state_lookup.set_index("State"),
    on="State",
    how="left"
)

print("\nJoined Dataset:")
print(joined_data.head())

merged_data.to_csv(
    output_folder / "merged_data.csv",
    index=False
)

joined_data.to_csv(
    output_folder / "joined_data.csv",
    index=False
)


# ============================================================
# CORRELATION ANALYSIS
# ============================================================

print("\n========== CORRELATION ANALYSIS ==========")

correlation = df[
    ["Age", "Year", "Month", "Quarter"]
].corr()

print("\nCorrelation Matrix:")
print(correlation)

correlation.to_csv(
    output_folder / "correlation_matrix.csv"
)


# ============================================================
# DATA VISUALIZATION
# ============================================================

print("\n========== DATA VISUALIZATION ==========")

sns.set_theme()

# 52. Bar Chart: Accident Type
plt.figure(figsize=(10, 6))

df["Type of Accident"].value_counts().plot(kind="bar")

plt.title("Accident Records by Type")
plt.xlabel("Accident Type")
plt.ylabel("Number of Records")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig(
    output_folder / "accident_type_bar_chart.png"
)

plt.show()


# 53. Pie Chart: Death or Alive
plt.figure(figsize=(7, 7))

df["Death or Alive"].value_counts().plot(
    kind="pie",
    autopct="%1.1f%%"
)

plt.title("Death or Alive Outcome")
plt.ylabel("")
plt.tight_layout()

plt.savefig(
    output_folder / "death_alive_pie_chart.png"
)

plt.show()


# 54. Horizontal Bar Chart: Top 10 States
plt.figure(figsize=(10, 6))

df["State"].value_counts().head(10).sort_values().plot(
    kind="barh"
)

plt.title("Top 10 States by Sample Accident Records")
plt.xlabel("Number of Records")
plt.ylabel("State")
plt.tight_layout()

plt.savefig(
    output_folder / "top_states_bar_chart.png"
)

plt.show()


# 55. Line Chart: Year-wise Trend
plt.figure(figsize=(8, 5))

df.groupby("Year").size().sort_index().plot(
    kind="line",
    marker="o"
)

plt.title("Year-wise Accident Records")
plt.xlabel("Year")
plt.ylabel("Number of Records")
plt.grid(True)
plt.tight_layout()

plt.savefig(
    output_folder / "yearly_trend_line_chart.png"
)

plt.show()


# 56. Histogram: Age Distribution
plt.figure(figsize=(8, 5))

plt.hist(
    df["Age"],
    bins=15,
    edgecolor="black"
)

plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.tight_layout()

plt.savefig(
    output_folder / "age_distribution_histogram.png"
)

plt.show()


# 57. Heatmap: State vs Year
plt.figure(figsize=(12, 9))

sns.heatmap(
    pivot_table,
    cmap="YlOrRd",
    linewidths=0.3
)

plt.title("Accident Records by State and Year")
plt.tight_layout()

plt.savefig(
    output_folder / "state_year_heatmap.png"
)

plt.show()


# 58. Correlation Heatmap
plt.figure(figsize=(8, 6))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    center=0
)

plt.title("Correlation Heatmap")
plt.tight_layout()

plt.savefig(
    output_folder / "correlation_heatmap.png"
)

plt.show()


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n============================================")
print("INDIAN ROAD ACCIDENT ANALYSIS COMPLETED")
print("============================================")

print("\nTotal Records:", len(df))

print("\nTotal States/UTs:", df["State"].nunique())

print("\nTotal Death Records:",
      (df["Death or Alive"] == "Dead").sum())

print("\nTotal Alive Records:",
      (df["Death or Alive"] == "Alive").sum())

print("\nAll output files saved in:")
print(output_folder.resolve())

print("\nNote: This dataset contains synthetic sample data.")


# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.datasets import load_iris

# Set style for better looking plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

#Task 1: Load and Explore the Dataset
# Load the Iris dataset
iris = load_iris()
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

# Display the first few rows
print("First 5 rows of the dataset:")
print(df.head())

# Explore data structure i.e Data types and missing values
print("\nDataset information:")
df.info()

print("\nData types:")
print(df.dtypes)

print("\nMissing values:") # Check for missing values
print(df.isnull().sum())

# Cleaning the dataset 
# Handling missing values
# df = df.dropna() this would drop rows with any missing values
# Instead, we will fill missing values with the mean for numerical columns and mode for categorical columns
if df.isnull().sum().sum() > 0:
    print("\nCleaning dataset...")
    # Fill numerical columns with mean and categorical with mode
    for column in df.columns:
        if df[column].dtype in ['int64', 'float64']:
            df[column].fillna(df[column].mean(), inplace=True)
        else:
            df[column].fillna(df[column].mode()[0], inplace=True)
    print("Missing values handled!")
else:
    print("\nNo missing values found. Dataset is clean!")

# Task 2: Basic Data Analysis
print("\n" + "="*50)  #this 3 prints is just for better readability in output
print("TASK 2: BASIC DATA ANALYSIS") 
print("="*50)

# Basic statistics
print("\nBasic statistics for numerical columns:")
print(df.describe()) #describe function gives count, mean, std, min, 25%, 50%, 75%, max

# Group by species and compute mean of numerical columns
print("\nMean values by species:")
species_stats = df.groupby('species').mean() #groupby function groups data by species and mean() computes mean for each group
print(species_stats)

# Observations i.e To find patterns
print("\nInteresting findings:")
print("1. Setosa species has the smallest petal measurements")
print("2. Virginica species has the largest measurements overall")
print("3. Versicolor is intermediate between setosa and virginica")

# Calculate correlation matrix
correlation_matrix = df.select_dtypes(include=[np.number]).corr()
print("\nCorrelation matrix:")
print(correlation_matrix)

# Task 3: Data Visualization
print("\n" + "="*50)
print("TASK 3: DATA VISUALIZATION")
print("="*50)

# Create a figure with subplots
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Iris Dataset Analysis - Visualizations', fontsize=16, fontweight='bold')

# 1. Line chart (simulating trends over time by using index as pseudo-time)
# We'll create a line chart showing the trend of sepal length across samples
axes[0, 0].plot(df.index, df['sepal length (cm)'], label='Sepal Length', color='blue', alpha=0.7)
axes[0, 0].plot(df.index, df['petal length (cm)'], label='Petal Length', color='red', alpha=0.7)
axes[0, 0].set_title('Trend of Sepal and Petal Length Across Samples')
axes[0, 0].set_xlabel('Sample Index')
axes[0, 0].set_ylabel('Length (cm)')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# 2. Bar chart - average measurements by species
species_means = df.groupby('species').mean()
x = np.arange(len(species_means.index))
width = 0.2

axes[0, 1].bar(x - width, species_means['sepal length (cm)'], width, label='Sepal Length')
axes[0, 1].bar(x, species_means['sepal width (cm)'], width, label='Sepal Width')
axes[0, 1].bar(x + width, species_means['petal length (cm)'], width, label='Petal Length')
axes[0, 1].set_title('Average Measurements by Species')
axes[0, 1].set_xlabel('Species')
axes[0, 1].set_ylabel('Measurement (cm)')
axes[0, 1].set_xticks(x)
axes[0, 1].set_xticklabels(species_means.index)
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# 3. Histogram - distribution of sepal length
axes[1, 0].hist(df['sepal length (cm)'], bins=15, alpha=0.7, color='green', edgecolor='black')
axes[1, 0].set_title('Distribution of Sepal Length')
axes[1, 0].set_xlabel('Sepal Length (cm)')
axes[1, 0].set_ylabel('Frequency')
axes[1, 0].grid(True, alpha=0.3)

# 4. Scatter plot - sepal length vs petal length with species differentiation
colors = {'setosa': 'red', 'versicolor': 'green', 'virginica': 'blue'}
for species, color in colors.items():
    species_data = df[df['species'] == species]
    axes[1, 1].scatter(species_data['sepal length (cm)'], 
                      species_data['petal length (cm)'], 
                      alpha=0.7, 
                      label=species, 
                      color=color)

axes[1, 1].set_title('Sepal Length vs Petal Length by Species')
axes[1, 1].set_xlabel('Sepal Length (cm)')
axes[1, 1].set_ylabel('Petal Length (cm)')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Additional visualizations for better insights
print("\nAdditional visualizations:")

# Box plot to show distribution by species
plt.figure(figsize=(12, 6))
df_melted = pd.melt(df, id_vars="species", var_name="measurement", value_name="value")
sns.boxplot(x="measurement", y="value", hue="species", data=df_melted)
plt.title('Distribution of Measurements by Species')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Correlation heatmap
plt.figure(figsize=(8, 6))
numeric_df = df.select_dtypes(include=[np.number])
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', center=0)
plt.title('Correlation Heatmap of Numerical Features')
plt.tight_layout()
plt.show()

# Final observations
print("\n" + "="*50)
print("FINDINGS AND OBSERVATIONS")
print("="*50)

print("""
Key Findings:

1. Data Quality: The Iris dataset is clean with no missing values and proper data types.

2. Species Differences:
   - Setosa: Smallest petals, relatively wider sepals
   - Versicolor: Intermediate measurements
   - Virginica: Largest measurements overall

3. Correlations:
   - Strong positive correlation between petal length and petal width
   - Moderate correlation between sepal length and petal measurements
   - Sepal width shows weaker correlations with other features

4. Distributions:
   - Sepal length shows a roughly normal distribution
   - Clear separation between species in scatter plots, especially in petal measurements

5. Patterns:
   - The three species form distinct clusters in the feature space
   - This makes the Iris dataset excellent for classification tasks
""")

print("Analysis completed successfully!")
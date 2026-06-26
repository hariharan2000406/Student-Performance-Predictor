"""
Task 1: Load and Explore the Data
Project: Student Performance Predictor (SoftNexis AI/ML Task - 1)
Goal: Predict exam score based on study hours using Linear Regression
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ─────────────────────────────────────────
# 1. CREATE DATASET
# ─────────────────────────────────────────
data = {
    'Hours': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Score': [35, 45, 48, 52, 60, 68, 75, 82, 88, 95]
}
df = pd.DataFrame(data)

# ─────────────────────────────────────────
# 2. EXPLORE THE DATA
# ─────────────────────────────────────────
print("=" * 40)
print("STUDENT PERFORMANCE PREDICTOR")
print("Task 1: Load and Explore the Data")
print("=" * 40)

print("\n📋 First 5 rows:")
print(df.head())

print("\n📊 Data Statistics:")
print(df.describe().round(2))

print("\n🔍 Missing Values:")
print(df.isnull().sum())

print("\n📐 Dataset Shape:", df.shape)
print("   Rows:", df.shape[0], "| Columns:", df.shape[1])

print("\n📈 Correlation (Hours vs Score):")
corr = df['Hours'].corr(df['Score'])
print(f"   Pearson r = {corr:.4f}  →  Strong positive relationship")

# ─────────────────────────────────────────
# 3. VISUALIZATIONS
# ─────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle('Task 1: Data Exploration — Student Performance Predictor', 
             fontsize=14, fontweight='bold', y=1.02)

# Plot 1: Scatter plot
axes[0].scatter(df['Hours'], df['Score'], color='steelblue', s=100, edgecolors='navy', zorder=3)
axes[0].set_title('Hours Studied vs Exam Score')
axes[0].set_xlabel('Hours Studied')
axes[0].set_ylabel('Exam Score')
axes[0].grid(True, alpha=0.3)
for i, row in df.iterrows():
    axes[0].annotate(f"({row['Hours']},{row['Score']})", 
                     (row['Hours'], row['Score']), 
                     textcoords="offset points", xytext=(5, 5), fontsize=7)

# Plot 2: Distribution of scores
axes[1].hist(df['Score'], bins=5, color='salmon', edgecolor='black', alpha=0.8)
axes[1].axvline(df['Score'].mean(), color='red', linestyle='--', label=f"Mean={df['Score'].mean():.1f}")
axes[1].set_title('Distribution of Exam Scores')
axes[1].set_xlabel('Score')
axes[1].set_ylabel('Frequency')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

# Plot 3: Heatmap of correlation
corr_matrix = df.corr()
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='coolwarm', 
            ax=axes[2], linewidths=0.5, cbar_kws={'shrink': 0.8})
axes[2].set_title('Correlation Heatmap')

plt.tight_layout()
plt.savefig('task1_exploration.png', dpi=150, bbox_inches='tight')
plt.show()
print("\n✅ Plots saved as 'task1_exploration.png'")

# ─────────────────────────────────────────
# 4. SUMMARY / INSIGHTS
# ─────────────────────────────────────────
print("\n" + "=" * 40)
print("KEY INSIGHTS:")
print("=" * 40)
print(f"  • Dataset: {len(df)} students, 2 features")
print(f"  • Hours range : {df['Hours'].min()} – {df['Hours'].max()} hrs")
print(f"  • Score  range: {df['Score'].min()} – {df['Score'].max()} marks")
print(f"  • Avg Hours   : {df['Hours'].mean():.1f} hrs")
print(f"  • Avg Score   : {df['Score'].mean():.1f} marks")
print(f"  • Correlation : {corr:.4f} (strong positive ✅)")
print(f"  • Missing vals: {df.isnull().sum().sum()} (clean dataset ✅)")
print("\n  → Data is ready for Linear Regression in Task 2!")

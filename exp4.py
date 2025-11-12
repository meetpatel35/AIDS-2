# --- DIFFERENT GRAPHS FOR AI APPLICATIONS USING SEABORN ---

import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.datasets import make_classification

# Use a nice theme
sns.set(style="whitegrid")

# 1️⃣ SCATTER PLOT — Feature Relationship (used in Data Exploration)
X, y = make_classification(n_samples=100, n_features=2, n_redundant=0, random_state=42)
df = pd.DataFrame(X, columns=['Feature_1', 'Feature_2'])
df['Label'] = y

plt.figure(figsize=(6,4))
sns.scatterplot(x='Feature_1', y='Feature_2', hue='Label', palette='coolwarm', data=df)
plt.title("Scatter Plot — Feature Relationship in Classification")
plt.show()


# 2️⃣ HEATMAP — Correlation Matrix (Feature Correlation for Model Input)
data = pd.DataFrame({
    'Age': np.random.randint(18, 60, 50),
    'Experience': np.random.randint(1, 30, 50),
    'Salary': np.random.randint(30000, 120000, 50),
    'Performance_Score': np.random.rand(50)
})
plt.figure(figsize=(6,4))
sns.heatmap(data.corr(), annot=True, cmap='Blues', fmt=".2f")
plt.title("Heatmap — Feature Correlation (Useful for Feature Selection)")
plt.show()


# 3️⃣ BOX PLOT — Distribution of Prediction Errors (Model Evaluation)
errors = np.random.normal(loc=0, scale=2, size=100)
models = np.random.choice(['Linear Regression', 'Random Forest', 'Neural Network'], 100)
df_err = pd.DataFrame({'Model': models, 'Error': errors})

plt.figure(figsize=(6,4))
sns.boxplot(x='Model', y='Error', data=df_err, palette='Set2')
plt.title("Box Plot — Model Prediction Error Distribution")
plt.show()


# 4️⃣ BAR PLOT — Feature Importance in an AI Model
features = ['Age', 'Salary', 'Experience', 'Education', 'Region']
importance = [0.25, 0.35, 0.20, 0.10, 0.10]
df_imp = pd.DataFrame({'Feature': features, 'Importance': importance})

plt.figure(figsize=(6,4))
sns.barplot(x='Feature', y='Importance', data=df_imp, palette='viridis')
plt.title("Bar Plot — Feature Importance in AI Model")
plt.show()


# 5️⃣ PAIR PLOT — Visualizing Clusters or Feature Distributions
iris = sns.load_dataset("iris")
sns.pairplot(iris, hue='species', palette='husl')
plt.suptitle("Pair Plot — Visualizing Feature Distribution (Clustering/Classification)", y=1.02)
plt.show()

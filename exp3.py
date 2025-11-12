# --- DIFFERENT GRAPHS FOR AI APPLICATIONS USING MATPLOTLIB ---

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.datasets import make_classification
from sklearn.cluster import KMeans

# 1️⃣ LINE GRAPH — Training vs Validation Accuracy
epochs = np.arange(1, 11)
train_acc = [0.60, 0.70, 0.78, 0.82, 0.86, 0.88, 0.90, 0.92, 0.93, 0.94]
val_acc   = [0.58, 0.68, 0.74, 0.79, 0.82, 0.84, 0.85, 0.86, 0.86, 0.85]

plt.figure(figsize=(6,4))
plt.plot(epochs, train_acc, marker='o', label='Training Accuracy')
plt.plot(epochs, val_acc, marker='s', label='Validation Accuracy')
plt.title("Model Accuracy over Epochs")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.show()


# 2️⃣ BAR GRAPH — Feature Importance in an AI Model
features = ['Age', 'Salary', 'Experience', 'Education', 'Location']
importance = [0.25, 0.35, 0.20, 0.10, 0.10]

plt.figure(figsize=(6,4))
plt.bar(features, importance, color='teal')
plt.title("Feature Importance (AI Model)")
plt.ylabel("Importance")
plt.show()


# 3️⃣ CONFUSION MATRIX — Classification Evaluation
y_true = [0, 0, 1, 1, 0, 1, 0, 1]
y_pred = [0, 1, 1, 1, 0, 0, 0, 1]

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(4,4))
plt.imshow(cm, cmap='Blues')
plt.title("Confusion Matrix")
plt.colorbar()
plt.xlabel("Predicted")
plt.ylabel("Actual")
for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha='center', va='center', color='black')
plt.show()


# 4️⃣ ROC CURVE — Binary Classification Performance
y_score = np.array([0.1, 0.4, 0.35, 0.8, 0.2, 0.85, 0.6, 0.9])
fpr, tpr, _ = roc_curve(y_true, y_score)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(5,4))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC Curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', linestyle='--')
plt.title("ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.show()


# 5️⃣ SCATTER PLOT — K-Means Clustering Visualization
X, _ = make_classification(n_samples=100, n_features=2, n_redundant=0, n_clusters_per_class=1, random_state=42)
kmeans = KMeans(n_clusters=2, random_state=42)
kmeans.fit(X)
labels = kmeans.labels_
centers = kmeans.cluster_centers_

plt.figure(figsize=(6,4))
plt.scatter(X[:,0], X[:,1], c=labels, cmap='coolwarm', s=50)
plt.scatter(centers[:,0], centers[:,1], c='yellow', marker='X', s=200, label='Centroids')
plt.title("K-Means Clustering Result")
plt.legend()
plt.show()

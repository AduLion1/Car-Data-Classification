# Car-Data-Classification
import numpy as np

# -----------------------------
# Step 1: Define the data
# -----------------------------

# True labels
real_labels = np.array([True, True, False, True, True])

# Model predictions
model_1_preds = np.array([True, False, False, False, False])
model_2_preds = np.array([True, True, True, True, True])

# -----------------------------
# Step 2: Define a function to calculate metrics
# -----------------------------
def compute_metrics(true_labels, predictions):
    # True Positives, False Positives, False Negatives
    tp = ((true_labels == True) & (predictions == True)).sum()
    fp = ((true_labels == False) & (predictions == True)).sum()
    fn = ((true_labels == True) & (predictions == False)).sum()

    # Precision, Recall, F1 Score
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0

    return tp, fp, fn, precision, recall, f1

# -----------------------------
# Step 3: Calculate metrics for each model
# -----------------------------
model_1_metrics = compute_metrics(real_labels, model_1_preds)
model_2_metrics = compute_metrics(real_labels, model_2_preds)

# -----------------------------
# Step 4: Print results
# -----------------------------
print("Model 1 Metrics:")
print(f"True Positives: {model_1_metrics[0]}")
print(f"False Positives: {model_1_metrics[1]}")
print(f"False Negatives: {model_1_metrics[2]}")
print(f"Precision: {model_1_metrics[3]:.2f}")
print(f"Recall: {model_1_metrics[4]:.2f}")
print(f"F1 Score: {model_1_metrics[5]:.2f}\n")

print("Model 2 Metrics:")
print(f"True Positives: {model_2_metrics[0]}")
print(f"False Positives: {model_2_metrics[1]}")
print(f"False Negatives: {model_2_metrics[2]}")
print(f"Precision: {model_2_metrics[3]:.2f}")
print(f"Recall: {model_2_metrics[4]:.2f}")
print(f"F1 Score: {model_2_metrics[5]:.2f}")





# compare_models.py
# A simple script to compare performance of two models using Precision, Recall, and F1-score

import matplotlib.pyplot as plt

# Example model scores (replace with actual values)
model_1_precision = 0.85
model_1_recall = 0.80
model_1_f1 = 0.82

model_2_precision = 0.88
model_2_recall = 0.78
model_2_f1 = 0.83

# Metrics to compare
metrics = ['Precision', 'Recall', 'F1-score']
model_1_scores = [model_1_precision, model_1_recall, model_1_f1]
model_2_scores = [model_2_precision, model_2_recall, model_2_f1]

# X-axis positions
x = range(len(metrics))

# Plot bars for Model 1 and Model 2
plt.bar([i - 0.15 for i in x], model_1_scores, width=0.3, label='Model 1', color='skyblue')
plt.bar([i + 0.15 for i in x], model_2_scores, width=0.3, label='Model 2', color='salmon')

# Add labels and title
plt.xticks(x, metrics)
plt.ylim(0, 1)
plt.ylabel('Score')
plt.title('Comparison of Model Performance')
plt.legend()

# Display the plot
plt.tight_layout()
plt.show()

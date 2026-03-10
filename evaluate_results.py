import pickle
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import *

# -----------------------
# Load logs
# -----------------------
with open("evaluation_logs.pkl", "rb") as f:
    data = pickle.load(f)

y_true = np.array(data["y_true"])
y_pred = np.array(data["y_pred"])
fusion = np.array(data["fusion"])
fps = np.array(data["fps"])

# -----------------------
# Metrics
# -----------------------
accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, zero_division=0)
recall = recall_score(y_true, y_pred, zero_division=0)
f1 = f1_score(y_true, y_pred, zero_division=0)

print("\nRESULTS")
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1:", f1)

# -----------------------
# Graph 1 — Accuracy
# -----------------------
plt.figure()
plt.bar(["Accuracy"], [accuracy])
plt.title("Model Accuracy")
plt.show()

# -----------------------
# Graph 2 — PRF Scores
# -----------------------
plt.figure()
plt.bar(["Precision","Recall","F1"], [precision, recall, f1])
plt.title("Precision Recall F1")
plt.show()

# -----------------------
# Graph 3 — Confusion Matrix
# -----------------------
cm = confusion_matrix(y_true, y_pred)

plt.figure()
plt.imshow(cm)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.show()

# -----------------------
# Graph 4 — ROC Curve
# -----------------------
fpr, tpr, _ = roc_curve(y_true, fusion)
auc_score = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, label=f"AUC = {auc_score:.2f}")
plt.plot([0,1],[0,1])
plt.legend()
plt.title("ROC Curve")
plt.show()

# -----------------------
# Graph 5 — FPS Graph
# -----------------------
plt.figure()
plt.plot(fps)
plt.title("FPS Performance")
plt.xlabel("Frame")
plt.ylabel("FPS")
plt.show()

# -----------------------
# Save results table
# -----------------------
df = pd.DataFrame({
    "Accuracy":[accuracy],
    "Precision":[precision],
    "Recall":[recall],
    "F1":[f1],
    "Avg FPS":[fps.mean()]
})

df.to_csv("final_results.csv", index=False)
print("Results saved to final_results.csv")
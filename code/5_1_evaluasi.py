import pickle
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# 1️⃣ Load model SVM
with open("svm_model.pkl", "rb") as f:
    svm_model = pickle.load(f)

# 2️⃣ Load test set & label
with open("X_test.pkl", "rb") as f:
    X_test = pickle.load(f)
with open("y_test.pkl", "rb") as f:
    y_test = pickle.load(f)

# 3️⃣ Prediksi label
y_pred = svm_model.predict(X_test)

# 4️⃣ Buat confusion matrix
cm = confusion_matrix(y_test, y_pred, labels=['negatif','netral','positif'])

# 5️⃣ Visualisasi dengan heatmap
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['negatif','netral','positif'],
            yticklabels=['negatif','netral','positif'])
plt.xlabel("Prediksi")
plt.ylabel("Label Asli")
plt.title("Confusion Matrix - SVM Sentimen MLBB")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300)
plt.show()

print("✅ Confusion matrix selesai dibuat dan tersimpan: confusion_matrix.png")

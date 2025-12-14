# ==========================================
# Tahap 5.2 + 5.3 - Performance Metrics & Visualization
# By: Rangga Gumilang
# ==========================================

import pickle
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, accuracy_score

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

# 4️⃣ Hitung metrik performa
acc = accuracy_score(y_test, y_pred)
report_dict = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

# 5️⃣ Ubah ke dataframe agar mudah dibaca
report_df = pd.DataFrame(report_dict).transpose()

# 6️⃣ Simpan hasil ke CSV
report_df.to_csv("svm_classification_report.csv", index=True, encoding='utf-8-sig')
print(f"\n📊 Accuracy: {acc:.4f}")
print("✅ Metrik performa disimpan: svm_classification_report.csv")

# 7️⃣ Visualisasi metrics (bar chart)
# Filter hanya label sentimen
labels = ['negatif', 'netral', 'positif']
metrics = ['precision', 'recall', 'f1-score']
report_metrics = report_df.loc[labels, metrics]

# Buat bar chart
ax = report_metrics.plot(kind='bar', figsize=(10,6), rot=0)
ax.set_title("📊 Performance Metrics per Label Sentimen")
ax.set_ylabel("Score")
ax.set_ylim(0,1)
ax.legend(title="Metrics")
plt.grid(axis='y', linestyle='--', alpha=0.7)

# Simpan visualisasi
plt.tight_layout()
plt.savefig("svm_metrics_bar_chart.png", dpi=300)
plt.show()
print("✅ Visualisasi metrics disimpan: svm_metrics_bar_chart.png")

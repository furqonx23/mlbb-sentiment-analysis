# ==========================================
# Tahap 5.3 - Cross Validation (Opsional)
# By: Rangga Gumilang
# ==========================================

import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score

# 1️⃣ Load model SVM
with open("svm_model.pkl", "rb") as f:
    svm_model = pickle.load(f)

# 2️⃣ Load dataset TF-IDF & label
with open("X_tfidf.pkl", "rb") as f:
    X = pickle.load(f)
with open("y_labels.pkl", "rb") as f:
    y = pickle.load(f)

# 3️⃣ Inisialisasi Stratified K-Fold
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# 4️⃣ Lakukan cross-validation
cv_scores = cross_val_score(svm_model, X, y, cv=skf, scoring='accuracy')

# 5️⃣ Tampilkan hasil
print("📊 Hasil Cross Validation (5-Fold):")
for i, score in enumerate(cv_scores, start=1):
    print(f"Fold {i}: {score:.4f}")

print(f"\n✅ Rata-rata akurasi: {np.mean(cv_scores):.4f}")
print(f"✅ Standar deviasi akurasi: {np.std(cv_scores):.4f}")

# 6️⃣ Simpan hasil ke CSV
cv_results = pd.DataFrame({
    'fold': list(range(1, len(cv_scores)+1)),
    'accuracy': cv_scores
})

cv_results.to_csv("svm_crossval_results.csv", index=False, encoding='utf-8-sig')
print("✅ Hasil cross-validation disimpan: svm_crossval_results.csv")

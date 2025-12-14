# ==========================================
# Tahap 4.2 - Model Training (SVM)
# By: Rangga Gumilang
# ==========================================

import pickle
from sklearn.svm import SVC
from sklearn.metrics import classification_report

# 1️⃣ Baca dataset hasil split
with open("X_train.pkl", "rb") as f:
    X_train = pickle.load(f)

with open("y_train.pkl", "rb") as f:
    y_train = pickle.load(f)

with open("X_test.pkl", "rb") as f:
    X_test = pickle.load(f)

with open("y_test.pkl", "rb") as f:
    y_test = pickle.load(f)

print("📊 Ukuran data latih:", X_train.shape)
print("📊 Ukuran data uji:", X_test.shape)

# 2️⃣ Inisialisasi model SVM dengan kernel linear
svm_model = SVC(kernel='linear', probability=True, random_state=42)

# 3️⃣ Latih model
svm_model.fit(X_train, y_train)

print("\n✅ Model SVM berhasil dilatih!")

# 4️⃣ Evaluasi sederhana di data uji
y_pred = svm_model.predict(X_test)
print("\n🧾 Laporan klasifikasi (data uji):")
print(classification_report(y_test, y_pred, digits=4))

# 5️⃣ Simpan model SVM
with open("svm_model.pkl", "wb") as f:
    pickle.dump(svm_model, f)

print("\n🎉 Tahap 4.2 selesai!")
print("📁 File tersimpan: svm_model.pkl")

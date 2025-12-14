import pickle
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

# 1️⃣ Load model SVM yang sudah dilatih
with open("svm_model.pkl", "rb") as f:
    svm_model = pickle.load(f)

# 2️⃣ Load data uji
with open("X_test.pkl", "rb") as f:
    X_test = pickle.load(f)
with open("y_test.pkl", "rb") as f:
    y_test = pickle.load(f)

# 3️⃣ Prediksi label sentimen
y_pred = svm_model.predict(X_test)

# 4️⃣ Tampilkan laporan klasifikasi
print("🧾 Laporan klasifikasi (data test):")
print(classification_report(y_test, y_pred, zero_division=0, digits=4))

# 5️⃣ Tampilkan confusion matrix
cm = confusion_matrix(y_test, y_pred, labels=['negatif','netral','positif'])
print("\n🗂 Confusion Matrix:")
print(cm)

# 6️⃣ Simpan hasil prediksi ke CSV
df_results = pd.DataFrame({
    'true_label': y_test,
    'predicted_label': y_pred
})
df_results.to_csv("mlbb_test_predictions.csv", index=False, encoding='utf-8-sig')

print("\n🎉 Prediksi selesai! Hasil disimpan di: mlbb_test_predictions.csv")

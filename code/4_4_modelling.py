import pickle
import pandas as pd

# 1️⃣ Simpan model SVM (jika belum tersimpan sebelumnya)
with open("svm_model.pkl", "rb") as f:
    svm_model = pickle.load(f)

# Model sudah tersimpan sebelumnya, tapi bisa overwrite:
with open("svm_model.pkl", "wb") as f:
    pickle.dump(svm_model, f)

print("✅ Model SVM tersimpan di: svm_model.pkl")

# 2️⃣ Load hasil prediksi (jika belum tersimpan sebelumnya)
try:
    df_results = pd.read_csv("mlbb_test_predictions.csv", encoding='utf-8-sig')
except FileNotFoundError:
    print("⚠️ File hasil prediksi tidak ditemukan, silakan jalankan Tahap 4.3 terlebih dahulu.")
    raise

# 3️⃣ Simpan hasil prediksi sebagai CSV untuk analisis lanjutan
df_results.to_csv("mlbb_test_predictions_final.csv", index=False, encoding='utf-8-sig')

print("✅ Hasil prediksi tersimpan di: mlbb_test_predictions_final.csv")

# ==========================================
# Tahap 3.2 - Label Encoding
# By: Rangga Gumilang
# ==========================================

import pandas as pd
from sklearn.preprocessing import LabelEncoder
import pickle

# 1️⃣ Baca data hasil cleaning
file_path = "mlbb_reviews_step_cleaned.csv"
df = pd.read_csv(file_path, encoding='utf-8-sig', sep=';')

print("📊 Jumlah data:", len(df))
print("🧩 Kolom yang tersedia:", list(df.columns))

# 2️⃣ Buat fungsi untuk mengonversi score menjadi label sentimen
def score_to_sentiment(score):
    if score <= 2:
        return "negatif"
    elif score == 3:
        return "netral"
    else:
        return "positif"

# 3️⃣ Terapkan fungsi pada kolom score
df['sentiment'] = df['score'].apply(score_to_sentiment)

print("\n✅ Konversi skor ke label sentimen selesai!")
print(df['sentiment'].value_counts())

# 4️⃣ Encode label sentimen menjadi angka (0, 1, 2)
label_encoder = LabelEncoder()
y_labels = label_encoder.fit_transform(df['sentiment'])

# 5️⃣ Simpan hasil encoding dalam format pickle
with open("y_labels.pkl", "wb") as f:
    pickle.dump(y_labels, f)

# 6️⃣ Simpan versi dataset yang sudah ada kolom sentimen
df.to_csv("mlbb_reviews_step_labeled.csv", index=False, encoding='utf-8-sig', sep=';')

# 7️⃣ Tampilkan hasil akhir
print("\n🎯 Label encoding selesai!")
print("📁 File tersimpan:")
print("- y_labels.pkl (label numerik untuk training)")
print("- mlbb_reviews_step_labeled.csv (dataset dengan kolom sentiment)")
print("\n🔢 Mapping label:")
for i, label in enumerate(label_encoder.classes_):
    print(f"{i} → {label}")

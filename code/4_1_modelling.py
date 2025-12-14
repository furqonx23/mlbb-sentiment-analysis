# ==========================================
# Tahap 4.1 - Split Dataset (Train-Test Split)
# By: Rangga Gumilang
# ==========================================

import pickle
from sklearn.model_selection import train_test_split

# 1️⃣ Baca hasil TF-IDF (fitur) dari tahap 3.1
with open("X_tfidf.pkl", "rb") as f:
    X_tfidf = pickle.load(f)

# 2️⃣ Baca hasil label (target) dari tahap 3.4
with open("y_labels.pkl", "rb") as f:
    y_labels = pickle.load(f)

print("📐 Ukuran data TF-IDF:", X_tfidf.shape)
print("🎯 Jumlah label:", len(y_labels))

# 3️⃣ Bagi dataset menjadi data latih dan data uji
#     - 80% untuk training
#     - 20% untuk testing
X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf,
    y_labels,
    test_size=0.2,
    random_state=42,
    stratify=y_labels   # pastikan distribusi label seimbang di train/test
)

print("\n✅ Pembagian data selesai!")
print("📊 Jumlah data latih:", X_train.shape[0])
print("📊 Jumlah data uji:", X_test.shape[0])

# 4️⃣ Simpan hasil pembagian dataset
with open("X_train.pkl", "wb") as f:
    pickle.dump(X_train, f)

with open("X_test.pkl", "wb") as f:
    pickle.dump(X_test, f)

with open("y_train.pkl", "wb") as f:
    pickle.dump(y_train, f)

with open("y_test.pkl", "wb") as f:
    pickle.dump(y_test, f)

print("\n🎉 Tahap 4.1 selesai!")
print("📁 File tersimpan:")
print("- X_train.pkl")
print("- X_test.pkl")
print("- y_train.pkl")
print("- y_test.pkl")

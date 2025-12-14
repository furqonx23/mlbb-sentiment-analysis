# ==========================================
# Tahap 3.4 - Save Final Dataset
# By: Rangga Gumilang
# ==========================================

import pandas as pd
import pickle
from scipy.sparse import csr_matrix

# 1️⃣ Baca data label sentimen (dari Tahap 3.2)
df = pd.read_csv("mlbb_reviews_step_labeled.csv", encoding='utf-8-sig', sep=';')
print("📊 Jumlah data label:", len(df))

# 2️⃣ Baca hasil TF-IDF dari Tahap 3.1
with open("X_tfidf.pkl", "rb") as f:
    X_tfidf = pickle.load(f)

print("📐 Bentuk matriks TF-IDF:", X_tfidf.shape)

# 3️⃣ Gabungkan informasi label & teks asli untuk referensi (bukan langsung X)
#    — ini berguna untuk dokumentasi & analisis tambahan nanti
final_df = df[['reviewId', 'userName', 'score', 'sentiment', 'clean_stemmed']].copy()

# 4️⃣ Simpan label (y) dalam format pickle agar mudah dipakai untuk training
y_labels = df['sentiment'].astype(str).tolist()

with open("y_labels.pkl", "wb") as f:
    pickle.dump(y_labels, f)

# 5️⃣ (Opsional) Simpan versi ringan dataset (tanpa TF-IDF) untuk visualisasi atau analisis manual
final_df.to_csv("mlbb_reviews_ready.csv", index=False, encoding='utf-8-sig', sep=';')

# 6️⃣ Verifikasi
print("\n✅ Dataset final siap untuk modeling!")
print("🧩 Ringkasan Label:")
print(final_df['sentiment'].value_counts())

print("\n📁 File yang dihasilkan:")
print("- X_tfidf.pkl       → Vektor numerik hasil TF-IDF")
print("- y_labels.pkl      → Label sentimen (negatif, netral, positif)")
print("- mlbb_reviews_ready.csv → Dataset gabungan siap modeling")

# 7️⃣ (Opsional) Konfirmasi tipe data
print("\n🔍 Contoh data final:")
print(final_df.head(5))

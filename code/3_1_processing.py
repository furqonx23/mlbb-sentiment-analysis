# ==========================================
# Tahap 3.1 - TF-IDF Vectorization
# By: Rangga Gumilang
# ==========================================

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import pickle

# 1️⃣ Baca data hasil cleaning
file_path = "mlbb_reviews_step_cleaned.csv"
df = pd.read_csv(file_path, encoding='utf-8-sig', sep=';')

print("📊 Jumlah data:", len(df))
print("🧹 Kolom yang tersedia:", list(df.columns))

# 2️⃣ Ambil kolom teks yang sudah di-stemming untuk representasi
texts = df['clean_stemmed'].astype(str).tolist()

# 3️⃣ Inisialisasi TF-IDF Vectorizer
vectorizer = TfidfVectorizer(
    max_features=5000,    # batasi fitur untuk efisiensi
    min_df=5,             # kata muncul minimal di 5 dokumen
    max_df=0.8,           # abaikan kata yang muncul di >80% dokumen
    ngram_range=(1,2)     # ambil unigram dan bigram
)

# 4️⃣ Fit dan transform teks menjadi vektor TF-IDF
X_tfidf = vectorizer.fit_transform(texts)

print("✅ TF-IDF vectorization selesai!")
print("📐 Ukuran matriks TF-IDF:", X_tfidf.shape)

# 5️⃣ Simpan hasil TF-IDF dalam format pickle (agar mudah dipakai lagi)
with open("X_tfidf.pkl", "wb") as f:
    pickle.dump(X_tfidf, f)

# 6️⃣ Simpan daftar fitur (kata yang digunakan)
feature_names = vectorizer.get_feature_names_out()
with open("tfidf_feature_names.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(feature_names))

print("\n🎉 Tahap 3.1 selesai!")
print("📁 File tersimpan:")
print("- X_tfidf.pkl (vektor hasil TF-IDF)")
print("- tfidf_feature_names.txt (daftar kata fitur)")

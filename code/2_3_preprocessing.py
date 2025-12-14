import pandas as pd
import nltk
from nltk.corpus import stopwords

# 1️⃣ Unduh daftar stopwords bahasa Indonesia (hanya sekali)
nltk.download('stopwords')

# 2️⃣ Ambil daftar stopwords bahasa Indonesia
stop_words = set(stopwords.words('indonesian'))

# 3️⃣ Baca hasil tahap sebelumnya
file_path = "mlbb_reviews_step2.csv"
df = pd.read_csv(file_path, encoding='utf-8-sig')

print("📊 Jumlah data sebelum penghapusan stopwords:", len(df))

# 🧩 Tambahan: pastikan kolom teks valid
if 'clean_content' not in df.columns:
    raise KeyError("Kolom 'clean_content' tidak ditemukan dalam dataset!")

# Ubah NaN menjadi string kosong dan pastikan semuanya string
df['clean_content'] = df['clean_content'].fillna('').astype(str)

# 4️⃣ Fungsi untuk menghapus stopwords
def remove_stopwords(text):
    # Jika bukan string, ubah jadi kosong
    if not isinstance(text, str):
        return ''
    # Pisahkan kata, hapus stopword, lalu gabungkan kembali
    words = text.split()
    filtered_words = [word for word in words if word not in stop_words]
    return ' '.join(filtered_words)

# 5️⃣ Terapkan pada kolom 'clean_content'
df['clean_no_stopwords'] = df['clean_content'].apply(remove_stopwords)

# 6️⃣ Tampilkan contoh hasil
print("\n🧾 Contoh hasil penghapusan stopwords:")
print(df[['clean_content', 'clean_no_stopwords']].head(5))

# 7️⃣ Simpan hasilnya
output_path = "mlbb_reviews_step3.csv"
df.to_csv(output_path, index=False, encoding='utf-8-sig')

print("\n🎉 Tahap 2.3 selesai tanpa error!")
print(f"✅ Data disimpan di: {output_path}")

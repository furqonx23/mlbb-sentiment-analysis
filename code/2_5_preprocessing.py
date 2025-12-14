import pandas as pd
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

# 1️⃣ Baca hasil tahap sebelumnya
file_path = "mlbb_reviews_step4.csv"
df = pd.read_csv(file_path, encoding='utf-8-sig')

print("📊 Jumlah data sebelum stemming:", len(df))

# 2️⃣ Inisialisasi Stemmer Bahasa Indonesia
factory = StemmerFactory()
stemmer = factory.create_stemmer()

# 3️⃣ Terapkan stemming ke kolom 'clean_final'
def apply_stemming(text):
    text = str(text)
    return stemmer.stem(text)

df['clean_stemmed'] = df['clean_final'].apply(apply_stemming)

# 4️⃣ Tampilkan contoh hasil
print("\n🧾 Contoh hasil stemming:")
print(df[['clean_final', 'clean_stemmed']].head(5))

# 5️⃣ Simpan hasil akhir tahap cleaning
output_path = "mlbb_reviews_step_cleaned.csv"
df.to_csv(output_path, index=False, encoding='utf-8-sig', sep=';')

print("\n🎉 Tahap 2.5 (Stemming) selesai!")
print(f"Data akhir cleaning disimpan di: {output_path}")

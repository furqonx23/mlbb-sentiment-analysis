import pandas as pd
import re

# 1️⃣ Baca hasil tahap sebelumnya
file_path = "mlbb_reviews_step3.csv"
df = pd.read_csv(file_path, encoding='utf-8-sig')

print("📊 Jumlah data yang akan diproses:", len(df))

# 2️⃣ Kamus normalisasi (bisa kamu tambah sesuai kebutuhan)
normalization_dict = {
    "gk": "tidak", "ga": "tidak", "nggak": "tidak", "tdk": "tidak", "engga": "tidak",
    "bgt": "banget", "bngt": "banget", "bgd": "banget", "sbnrnya": "sebenarnya",
    "udh": "sudah", "udah": "sudah", "dpt": "dapat", "blm": "belum", "skrg": "sekarang",
    "tp": "tapi", "yg": "yang", "dg": "dengan", "sm": "sama", "dr": "dari",
    "mksh": "makasih", "makasih": "terima kasih", "trimakasih": "terima kasih",
    "pls": "tolong", "plis": "tolong", "gw": "saya", "gue": "saya", "ane": "saya"
}

# 3️⃣ Fungsi tokenisasi + normalisasi
def tokenize_and_normalize(text):
    # Pastikan teks berupa string
    text = str(text).lower()
    # Tokenisasi sederhana
    tokens = text.split()
    # Normalisasi slang
    normalized_tokens = [normalization_dict.get(word, word) for word in tokens]
    return normalized_tokens

# 4️⃣ Terapkan ke kolom hasil stopwords
df['tokens'] = df['clean_no_stopwords'].apply(tokenize_and_normalize)

# 5️⃣ Gabungkan kembali hasil token ke bentuk string normalisasi
df['clean_final'] = df['tokens'].apply(lambda x: ' '.join(x))

# 6️⃣ Tampilkan contoh hasil
print("\n🧾 Contoh hasil tokenisasi dan normalisasi:")
print(df[['clean_no_stopwords', 'tokens', 'clean_final']].head(5))

# 7️⃣ Simpan hasil tahap ini
output_path = "mlbb_reviews_step4.csv"
df.to_csv(output_path, index=False, encoding='utf-8-sig')

print("\n🎉 Tahap 2.4 selesai!")
print(f"Data disimpan di: {output_path}")

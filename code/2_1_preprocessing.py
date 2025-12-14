import pandas as pd

# 1️⃣ Baca data hasil scraping
file_path = "mlbb_reviews_raw.csv"
df = pd.read_csv(file_path, encoding='utf-8-sig')

print("📊 Jumlah data awal:", len(df))

# 2️⃣ Hapus duplikat berdasarkan 'reviewId'
df = df.drop_duplicates(subset='reviewId')
print("✅ Setelah hapus duplikat:", len(df))

# 3️⃣ Hapus baris dengan ulasan kosong (content = NaN atau string kosong)
df = df.dropna(subset=['content'])
df = df[df['content'].str.strip() != '']
print("✅ Setelah hapus ulasan kosong:", len(df))

# 4️⃣ Simpan hasil ke file baru
output_path = "mlbb_reviews_step1.csv"
df.to_csv(output_path, index=False, encoding='utf-8-sig')

print("\n🎉 Tahap 2.1 selesai!")
print(f"Data bersih disimpan di: {output_path}")

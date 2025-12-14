import pandas as pd
import re

# 1️⃣ Baca data hasil Tahap 2.1
file_path = "mlbb_reviews_step1.csv"
df = pd.read_csv(file_path, encoding='utf-8-sig')

print("📊 Jumlah data sebelum pembersihan:", len(df))

# 2️⃣ Fungsi untuk membersihkan teks
def clean_text(text):
    text = str(text).lower()                             # ubah ke huruf kecil
    text = re.sub(r'\d+', '', text)                      # hapus angka
    text = re.sub(r'[^\w\s]', '', text)                  # hapus tanda baca
    text = re.sub(r'[\U00010000-\U0010ffff]', '', text)  # hapus emoji
    text = re.sub(r'\s+', ' ', text).strip()             # hapus spasi berlebih
    return text

# 3️⃣ Terapkan ke kolom 'content'
df['clean_content'] = df['content'].apply(clean_text)

# 4️⃣ Tampilkan contoh hasil
print("\n🧾 Contoh hasil pembersihan:")
print(df[['content', 'clean_content']].head(5))

# 5️⃣ Simpan hasil
output_path = "mlbb_reviews_step2.csv"
df.to_csv(output_path, index=False, encoding='utf-8-sig')

print("\n🎉 Tahap 2.2 selesai!")
print(f"Data bersih disimpan di: {output_path}")

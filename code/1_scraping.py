from google_play_scraper import reviews, Sort
import pandas as pd
import time

app_id = 'com.mobile.legends'  # ID resmi di Google Play

all_reviews = []
print("🔄 Mengambil data ulasan dari Play Store...")

for i in range(10):  # ambil 10 batch (bisa diubah sesuai kebutuhan)
    result, _ = reviews(
        app_id,
        lang='id',            # bahasa Indonesia
        country='id',         # wilayah Indonesia
        sort=Sort.NEWEST,     # urut berdasarkan terbaru
        count=500,            # jumlah ulasan per batch
        filter_score_with=None  # ambil semua rating (1–5)
    )
    all_reviews.extend(result)
    print(f"✅ Batch {i+1} selesai. Total data sejauh ini: {len(all_reviews)}")
    time.sleep(2) 

df = pd.DataFrame(all_reviews)

print("\n📋 Kolom yang ditemukan di hasil scraping:")
print(df.columns.tolist())

columns_to_keep = [
    'reviewId', 'userName', 'at', 'score',
    'content', 'thumbsUpCount',
    'reviewCreatedVersion', 'appVersion',
    'replyContent', 'repliedAt'
]
columns_to_keep = [col for col in columns_to_keep if col in df.columns]

df = df[columns_to_keep]
df = df.fillna("")

output_file = "mlbb_reviews_raw.csv"
df.to_csv(output_file, index=False, encoding='utf-8-sig')

print("\n🎉 Scraping selesai tanpa error!")
print(f"Total ulasan terkumpul: {len(df)}")
print(f"Data disimpan di: {output_file}")
print("\n📊 Contoh 5 data teratas:")
print(df.head())

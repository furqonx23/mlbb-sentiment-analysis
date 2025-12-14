# ==========================================
# Tahap 3.3 - Exploratory Check (Distribusi Label & Word Frequency - Profesional)
# By: Rangga Gumilang
# ==========================================

import pandas as pd
from collections import Counter
import matplotlib.pyplot as plt
from wordcloud import WordCloud

# 1️⃣ Baca dataset hasil tahap sebelumnya
file_path = "mlbb_reviews_step_labeled.csv"
df = pd.read_csv(file_path, encoding='utf-8-sig', sep=';')

print("📊 Jumlah data:", len(df))
print("🧩 Kolom tersedia:", list(df.columns))

# 2️⃣ Cek distribusi label sentimen
sentiment_counts = df['sentiment'].value_counts()
print("\n📈 Distribusi Label Sentimen:")
print(sentiment_counts)

# 3️⃣ Visualisasi distribusi label dalam bentuk DONUT CHART
plt.figure(figsize=(6,6))
colors = ['#ff6b6b', '#feca57', '#1dd1a1']  # merah, kuning, hijau
wedges, texts, autotexts = plt.pie(
    sentiment_counts,
    labels=sentiment_counts.index,
    autopct='%1.1f%%',
    startangle=90,
    colors=colors,
    wedgeprops=dict(width=0.4)
)
plt.setp(autotexts, size=12, weight="bold", color="black")
plt.title('Distribusi Label Sentimen (Donut Chart)', fontsize=14)
plt.tight_layout()
plt.savefig('sentiment_distribution_donut.png', dpi=300)
plt.show()

# 4️⃣ Fungsi bantu: hitung frekuensi kata
def get_word_freq(texts):
    all_words = ' '.join(texts).split()
    return Counter(all_words)

# 5️⃣ Proses tiap kategori sentimen
sentiments = df['sentiment'].unique()

for s in sentiments:
    subset = df[df['sentiment'] == s]
    texts = subset['clean_stemmed'].dropna().tolist()
    freq = get_word_freq(texts)

    # ambil top 10 kata terbanyak
    top_words = freq.most_common(10)
    top_df = pd.DataFrame(top_words, columns=['Kata', 'Frekuensi'])

    print(f"\n🔍 Top 10 kata paling sering pada sentimen '{s}':")
    print(top_df)

    # 🔹 WordCloud
    wc = WordCloud(width=800, height=400, background_color='white', colormap='viridis')
    wc.generate_from_frequencies(freq)

    plt.figure(figsize=(8,4))
    plt.imshow(wc, interpolation='bilinear')
    plt.axis('off')
    plt.title(f'WordCloud - Sentimen {s}', fontsize=14)
    plt.tight_layout()
    plt.savefig(f'wordcloud_{s}.png', dpi=300)
    plt.show()

    # 🔹 Bar Chart untuk Top 10 Kata
    plt.figure(figsize=(8,5))
    plt.barh(top_df['Kata'][::-1], top_df['Frekuensi'][::-1], color='#54a0ff')
    plt.title(f"Top 10 Kata Paling Sering - Sentimen {s}", fontsize=13)
    plt.xlabel("Frekuensi")
    plt.ylabel("Kata")
    plt.grid(axis='x', linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(f'wordfreq_bar_{s}.png', dpi=300)
    plt.show()

print("\n🎯 Tahap 3.3 selesai dengan visualisasi profesional!")
print("📁 File output:")
print("- sentiment_distribution_donut.png → Donut Chart distribusi label")
print("- wordcloud_[sentimen].png → WordCloud tiap kategori (negatif, netral, positif)")
print("- wordfreq_bar_[sentimen].png → Bar chart 10 kata paling sering per kategori")

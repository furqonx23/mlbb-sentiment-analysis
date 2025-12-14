# ==========================================
# Tahap 6 - Visualisasi & Insight
# ==========================================

import pandas as pd
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from collections import Counter

# 1️⃣ Load dataset hasil final
file_path = "mlbb_reviews_ready.csv"
df = pd.read_csv(file_path, encoding='utf-8-sig', sep=';')

print("📊 Jumlah data:", len(df))
print("🧹 Kolom yang tersedia:", list(df.columns))

# 2️⃣ Pastikan ada kolom 'tokens' dan 'sentiment_label'
df['tokens'] = df['clean_stemmed'].astype(str)

def map_sentiment(score):
    if score in [1, 2]:
        return 'negatif'
    elif score == 3:
        return 'netral'
    else:  # 4-5
        return 'positif'

if 'sentiment_label' not in df.columns:
    df['sentiment_label'] = df['score'].apply(map_sentiment)

# 3️⃣ Fungsi untuk WordCloud
def generate_wordcloud(text, title, filename):
    wc = WordCloud(
        width=800, height=400,
        background_color='white',
        max_words=100,
        colormap='viridis'
    ).generate(text)
    
    plt.figure(figsize=(10,5))
    plt.imshow(wc, interpolation='bilinear')
    plt.axis('off')
    plt.title(title, fontsize=16)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.show()
    print(f"✅ WordCloud disimpan: {filename}")

# 4️⃣ Fungsi untuk Bar Chart frekuensi kata
def generate_freq_bar(tokens_list, title, filename, top_n=20):
    all_words = " ".join(tokens_list).split()
    counter = Counter(all_words)
    most_common = counter.most_common(top_n)
    words, counts = zip(*most_common)
    
    plt.figure(figsize=(12,6))
    plt.bar(words, counts, color='skyblue')
    plt.xticks(rotation=45, ha='right')
    plt.ylabel("Frekuensi")
    plt.title(title, fontsize=16)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.show()
    print(f"✅ Bar chart disimpan: {filename}")

# 5️⃣ Fungsi untuk Pie chart distribusi sentimen
def generate_sentiment_pie(df, filename):
    sentiment_counts = df['sentiment_label'].value_counts()
    plt.figure(figsize=(6,6))
    plt.pie(sentiment_counts, labels=sentiment_counts.index, autopct='%1.1f%%', colors=['#FF6F61','#FFD700','#6AA84F'])
    plt.title("Distribusi Sentimen")
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.show()
    print(f"✅ Pie chart distribusi sentimen disimpan: {filename}")

# 6️⃣ Buat visualisasi per kategori sentimen
for sentiment in df['sentiment_label'].unique():
    subset_tokens = df[df['sentiment_label'] == sentiment]['tokens']
    text = " ".join(subset_tokens)
    
    # WordCloud
    generate_wordcloud(text, f"WordCloud - {sentiment.capitalize()}", f"wordcloud_{sentiment}.png")
    
    # Bar chart frekuensi kata
    generate_freq_bar(subset_tokens, f"Top Words - {sentiment.capitalize()}", f"freq_bar_{sentiment}.png")

# 7️⃣ Distribusi sentimen
generate_sentiment_pie(df, "sentiment_distribution.png")

# 8️⃣ Insight ringkas (contoh)
for sentiment in df['sentiment_label'].unique():
    subset_tokens = df[df['sentiment_label'] == sentiment]['tokens']
    all_words = " ".join(subset_tokens).split()
    most_common = Counter(all_words).most_common(5)
    print(f"\n📌 Kata dominan untuk '{sentiment}': {[word for word, _ in most_common]}")

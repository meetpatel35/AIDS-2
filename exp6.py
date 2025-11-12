https://www.kaggle.com/datasets/mohamedjamyl/music-recommendation-system-datasets



# music_recommender.py
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

# 1. Load data
# Adjust file path/name based on downloaded CSV
df = pd.read_csv('songs_metadata.csv')  # assume the dataset has this name/format

# 2. Basic EDA
print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())
print(df.head())

# Check missing values
print(df.isna().sum().sort_values(ascending=False).head(10))

# Feature distributions
import matplotlib.pyplot as plt
import seaborn as sns
sns.set(style="whitegrid")

plt.figure(figsize=(8,4))
sns.histplot(df['popularity'], kde=True, bins=30)
plt.title("Distribution of Song Popularity")
plt.xlabel("Popularity")
plt.show()

plt.figure(figsize=(8,4))
sns.histplot(df['danceability'], kde=True, bins=30)
plt.title("Distribution of Danceability")
plt.xlabel("Danceability")
plt.show()

# 3. Pre-processing & feature selection
# Choose numeric audio features for content-based similarity
feature_cols = ['danceability', 'energy', 'loudness', 'speechiness', 'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo']
df2 = df.dropna(subset=feature_cols + ['track_name','artist_name'])

# Scale features
scaler = StandardScaler()
features_scaled = scaler.fit_transform(df2[feature_cols])

# Compute cosine similarity matrix
cos_sim = cosine_similarity(features_scaled, features_scaled)

# 4. Recommendation function
def recommend_songs(song_name, artist_name=None, top_n=10):
    # find index of input song
    idx = df2[(df2['track_name'].str.lower()==song_name.lower()) & 
              (df2['artist_name'].str.lower()==artist_name.lower() if artist_name else True)].index
    if len(idx)==0:
        print("Song not found. Try another name/artist.")
        return []
    idx = idx[0]
    sim_scores = list(enumerate(cos_sim[idx]))
    # sort by similarity score descending (excluding itself)
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1: top_n+1]
    song_indices = [i[0] for i in sim_scores]
    return df2.iloc[song_indices][['track_name','artist_name','popularity']]

# 5. Example recommendation
song = "Shape of You"  # change to a song in your dataset
artist = "Ed Sheeran"  # optional
print("Recommendations for:", song, "by", artist)
print(recommend_songs(song, artist, top_n=5))

"""
recommender.py — Hybrid Recommendation Engine
Combines:
  1. Content-Based Filtering  → Genre similarity (TF-IDF + Cosine)
  2. Collaborative Filtering  → User rating patterns (SVD matrix factorization)
  3. Hybrid Score             → Weighted combination of both
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
import os

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

# ── Emoji map for genres ──────────────────────────────────────────────────
GENRE_EMOJI = {
    "Action": "💥", "Adventure": "🗺️", "Animation": "🎨",
    "Biography": "📖", "Children": "🧸", "Comedy": "😂",
    "Crime": "🔫", "Drama": "🎭", "Fantasy": "🧙",
    "History": "🏛️", "Horror": "👻", "Musical": "🎵",
    "Mystery": "🔍", "Romance": "💕", "Sci-Fi": "🚀",
    "Thriller": "😱", "War": "⚔️", "Western": "🤠",
}

GENRE_COLOR = {
    "Action": "#ff2d78",   "Adventure": "#ff8c00", "Animation": "#00e5ff",
    "Biography": "#a855f7","Children": "#ffd700",  "Comedy": "#00ff9d",
    "Crime": "#ffe600",    "Drama": "#4fc3f7",     "Fantasy": "#ce93d8",
    "History": "#bcaaa4",  "Horror": "#ef5350",    "Musical": "#f48fb1",
    "Mystery": "#7e57c2",  "Romance": "#f06292",   "Sci-Fi": "#00bcd4",
    "Thriller": "#ff7043", "War": "#78909c",       "Western": "#a1887f",
}


class HybridRecommender:
    def __init__(self):
        self.movies_df    = None
        self.ratings_df   = None
        self.tfidf_matrix = None
        self.cosine_sim   = None
        self.user_matrix  = None   # SVD result
        self.movie_matrix = None
        self.indices      = None   # title → index
        self._load_and_train()

    # ── 1. Load Data ─────────────────────────────────────────────────────
    def _load_and_train(self):
        self.movies_df  = pd.read_csv(os.path.join(DATA_DIR, "movies.csv"))
        self.ratings_df = pd.read_csv(os.path.join(DATA_DIR, "ratings.csv"))

        # Clean genres: "Action|Sci-Fi" → "Action Sci-Fi"
        self.movies_df["genres_clean"] = (
            self.movies_df["genres"].str.replace("|", " ", regex=False)
        )

        # Average rating per movie
        avg = (
            self.ratings_df.groupby("movieId")["rating"]
            .agg(["mean", "count"])
            .reset_index()
            .rename(columns={"mean": "avg_rating", "count": "num_ratings"})
        )
        self.movies_df = self.movies_df.merge(avg, on="movieId", how="left")
        self.movies_df["avg_rating"]  = self.movies_df["avg_rating"].fillna(3.0).round(2)
        self.movies_df["num_ratings"] = self.movies_df["num_ratings"].fillna(0).astype(int)

        # Index map
        self.movies_df.reset_index(drop=True, inplace=True)
        self.indices = pd.Series(
            self.movies_df.index,
            index=self.movies_df["title"]
        )

        self._train_content()
        self._train_collaborative()
        print("[Recommender] ✅ Trained successfully.")

    # ── 2. Content-Based: TF-IDF on Genres ───────────────────────────────
    def _train_content(self):
        tfidf = TfidfVectorizer(token_pattern=r"[^\s]+")
        self.tfidf_matrix = tfidf.fit_transform(self.movies_df["genres_clean"])
        self.cosine_sim   = cosine_similarity(self.tfidf_matrix, self.tfidf_matrix)

    # ── 3. Collaborative: SVD on User-Movie Rating Matrix ─────────────────
    def _train_collaborative(self):
        pivot = (
            self.ratings_df
            .pivot_table(index="userId", columns="movieId", values="rating")
            .fillna(0)
        )
        # Align columns to our movies list
        all_ids = self.movies_df["movieId"].tolist()
        for mid in all_ids:
            if mid not in pivot.columns:
                pivot[mid] = 0.0
        pivot = pivot[all_ids]

        svd = TruncatedSVD(n_components=20, random_state=42)
        self.user_matrix  = svd.fit_transform(pivot)
        self.movie_matrix = svd.components_  # shape: (20, n_movies)

    # ── 4. Content Score for a movie ─────────────────────────────────────
    def _content_scores(self, movie_idx: int) -> np.ndarray:
        return self.cosine_sim[movie_idx]

    # ── 5. Collaborative Score for a movie ───────────────────────────────
    def _collab_scores(self, movie_idx: int) -> np.ndarray:
        movie_vec = self.movie_matrix[:, movie_idx]           # latent factors
        scores = self.movie_matrix.T @ movie_vec              # dot with all movies
        # Normalize 0-1
        mn, mx = scores.min(), scores.max()
        if mx - mn < 1e-9:
            return np.zeros(len(scores))
        return (scores - mn) / (mx - mn)

    # ── 6. Hybrid Recommend ───────────────────────────────────────────────
    def recommend(self, title: str, top_n: int = 6,
                  content_weight: float = 0.5,
                  collab_weight:  float = 0.5) -> list[dict]:

        if title not in self.indices:
            return []

        idx = self.indices[title]

        content = self._content_scores(idx)
        collab  = self._collab_scores(idx)

        hybrid = content_weight * content + collab_weight * collab

        # Sort, skip itself
        sim_scores = sorted(
            [(i, s) for i, s in enumerate(hybrid) if i != idx],
            key=lambda x: x[1], reverse=True
        )[:top_n]

        results = []
        for i, score in sim_scores:
            row = self.movies_df.iloc[i]
            results.append(self._row_to_dict(row, score))
        return results

    # ── 7. Top-Rated movies ───────────────────────────────────────────────
    def top_rated(self, genre: str = "", top_n: int = 12) -> list[dict]:
        df = self.movies_df.copy()
        if genre:
            df = df[df["genres"].str.contains(genre, case=False, na=False)]
        df = df[df["num_ratings"] >= 3].sort_values("avg_rating", ascending=False)
        return [self._row_to_dict(row) for _, row in df.head(top_n).iterrows()]

    # ── 8. Search ─────────────────────────────────────────────────────────
    def search(self, query: str, genre: str = "") -> list[dict]:
        df = self.movies_df.copy()
        if query:
            df = df[df["title"].str.contains(query, case=False, na=False)]
        if genre:
            df = df[df["genres"].str.contains(genre, case=False, na=False)]
        return [self._row_to_dict(row) for _, row in df.iterrows()]

    # ── 9. All genres list ────────────────────────────────────────────────
    def all_genres(self) -> list[str]:
        genres = set()
        for g in self.movies_df["genres"]:
            for part in g.split("|"):
                genres.add(part.strip())
        return sorted(genres)

    # ── Helper: row → dict ────────────────────────────────────────────────
    def _row_to_dict(self, row, score: float = None) -> dict:
        primary_genre = row["genres"].split("|")[0]
        return {
            "id":          int(row["movieId"]),
            "title":       row["title"],
            "genres":      row["genres"],
            "year":        int(row["year"]),
            "avg_rating":  float(row["avg_rating"]),
            "num_ratings": int(row["num_ratings"]),
            "emoji":       GENRE_EMOJI.get(primary_genre, "🎬"),
            "color":       GENRE_COLOR.get(primary_genre, "#888"),
            "score":       round(float(score), 3) if score is not None else None,
        }

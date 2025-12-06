import argparse
import re
import sys
from typing import List, Dict

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

CUSTOM_STOPWORDS = {
    "trump", "donald", "turkeys", "president","white", "news", "national","members","new","office","service","end","said",
    "monday","wednesday","near","says","pardons","tuesday","year","articles","listen","pardoned","rep","guardsmen","shot"
}

def clean_text(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = s.lower()
    s = re.sub(r"https?://\S+|www\.\S+", " ", s)
    s = re.sub(r"[^a-z']+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def build_corpus(df: pd.DataFrame, text_cols: List[str]) -> List[str]:
    texts = []
    for _, row in df[text_cols].iterrows():
        parts = [clean_text(row.get(c, "")) for c in text_cols]
        texts.append(" ".join([p for p in parts if p]))
    return texts

def compute_tfidf_top_k(
    df: pd.DataFrame,
    topic_col: str,
    text_cols: List[str],
    k: int = 10,
    min_df: int = 1,
    max_df: float = 0.95,
) -> pd.DataFrame:
    if topic_col not in df.columns:
        raise ValueError(f"topic_col '{topic_col}' not in CSV columns: {list(df.columns)}")
    for c in text_cols:
        if c not in df.columns:
            raise ValueError(f"text column '{c}' not in CSV columns: {list(df.columns)}")
    corpus = build_corpus(df, text_cols)
    combined_stopwords = list(set(ENGLISH_STOP_WORDS) | {w.lower() for w in CUSTOM_STOPWORDS})
    vectorizer = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 1),
        sublinear_tf=True,
        min_df=min_df,
        max_df=max_df,
        stop_words=combined_stopwords,
        dtype=np.float32,
    )
    X = vectorizer.fit_transform(corpus)
    terms = np.array(vectorizer.get_feature_names_out())
    topic_to_indices: Dict[str, np.ndarray] = {}
    for idx, t in enumerate(df[topic_col].astype(str).tolist()):
        topic_to_indices.setdefault(t, []).append(idx)
    rows = []
    for topic, idx_list in topic_to_indices.items():
        idxs = np.array(idx_list, dtype=int)
        X_topic = X[idxs, :]
        if X_topic.shape[0] == 0:
            continue
        avg_tfidf = np.asarray(X_topic.mean(axis=0)).ravel()
        if k >= len(avg_tfidf):
            top_idx = np.argsort(-avg_tfidf)
        else:
            top_idx = np.argpartition(-avg_tfidf, kth=k-1)[:k]
            top_idx = top_idx[np.argsort(-avg_tfidf[top_idx])]
        for rank, j in enumerate(top_idx, start=1):
            rows.append({
                "topic": topic,
                "rank": rank,
                "word": terms[j],
                "tfidf": float(avg_tfidf[j]),
                "doc_count_in_topic": int(len(idxs)),
            })
    out_df = pd.DataFrame(rows).sort_values(["topic", "rank"], ascending=[True, True])
    return out_df

def main(argv=None):
    parser = argparse.ArgumentParser(description="Compute top TF-IDF words per topic.")
    parser.add_argument("--csv", default="trump_articles_with_topics.csv", help="Path to input CSV with articles.")
    parser.add_argument("--topic_col", default="topic_code", help="Column with topic labels (default: topic_code).")
    parser.add_argument(
        "--text_cols",
        nargs="+",
        default=["title", "description", "snippet", "coding_text", "keywords"],
        help="Text columns to concatenate (default: title description snippet coding_text keywords).",
    )
    parser.add_argument("--out", default="topwords.csv", help="Output CSV path (default: topwords.csv).")
    parser.add_argument("--k", type=int, default=10, help="Top K words per topic (default: 10).")
    parser.add_argument("--min_df", type=int, default=1, help="Ignore terms with document frequency < min_df (default: 1).")
    parser.add_argument("--max_df", type=float, default=0.95, help="Ignore terms with document frequency > max_df (default: 0.95).")
    args = parser.parse_args(argv)
    df = pd.read_csv(args.csv)
    result = compute_tfidf_top_k(
        df=df,
        topic_col=args.topic_col,
        text_cols=args.text_cols,
        k=args.k,
        min_df=args.min_df,
        max_df=args.max_df,
    )
    result.to_csv(args.out, index=False)
    for topic, sub in result.groupby("topic"):
        print(f"\nTopic {topic}")
        for _, row in sub.iterrows():
            print(f"{int(row['rank']):>2}. {row['word']}  (tfidf={row['tfidf']:.6f})")

if __name__ == "__main__":
    main()

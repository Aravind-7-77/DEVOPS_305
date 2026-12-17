"""
Knowledge Retrieval Module (nlp/retrieval.py)
---------------------------------------------
Implements semantic question retrieval using:
1. TF-IDF (Term Frequency-Inverse Document Frequency) Vectorizer
2. Cosine Similarity matrix calculation via scikit-learn

How it works:
- Every question variant in data/knowledge_base.json is indexed into TF-IDF vector space.
- Subword character n-gram (char_wb) vectorization is used for matching, providing inherent
  resilience to typos, informal spellings, and morphological variants without external APIs.
- A secondary word-level TF-IDF vectorizer extracts meaningful lexical terms and weights
  specifically for display in the Text Processing workflow view.
- Cosine similarity evaluates the angle between the user's vector and each stored question vector.
- The highest-scoring knowledge entry is selected.
- If similarity is below 0.30, the system detects ambiguity, flags the message as unanswered,
  and suggests the two closest candidate topics.

NO keyword if/else statements are used; matching is purely mathematical vector similarity.
"""

import json
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .preprocess import clean_text

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KB_PATH = os.path.join(BASE_DIR, "data", "knowledge_base.json")


class KnowledgeRetriever:
    """
    Manages the knowledge base corpus, TF-IDF vectorization,
    and cosine similarity matching.
    """

    def __init__(self, kb_file_path: str = KB_PATH):
        self.kb_file_path = kb_file_path
        self.entries = []
        self.corpus_texts = []
        self.corpus_metadata = []
        self.matching_vectorizer = None
        self.matching_matrix = None
        self.word_vectorizer = None
        self._load_and_index()

    def _load_and_index(self):
        """
        Loads the knowledge base JSON file and builds the TF-IDF indexes across all
        topic titles and question variants.
        """
        with open(self.kb_file_path, "r", encoding="utf-8") as f:
            self.entries = json.load(f)

        self.corpus_texts = []
        self.corpus_metadata = []

        for entry_idx, entry in enumerate(self.entries):
            # Index the main topic title
            cleaned_topic = clean_text(entry["topic"])
            self.corpus_texts.append(cleaned_topic)
            self.corpus_metadata.append(
                {
                    "entry_idx": entry_idx,
                    "matched_question": entry["topic"],
                    "is_topic": True,
                }
            )

            # Index every question variant
            for q in entry.get("questions", []):
                cleaned_q = clean_text(q)
                if cleaned_q:
                    self.corpus_texts.append(cleaned_q)
                    self.corpus_metadata.append(
                        {
                            "entry_idx": entry_idx,
                            "matched_question": q,
                            "is_topic": False,
                        }
                    )

        # 1. Matching Vectorizer: Subword character n-grams within word boundaries.
        # This provides robust typo tolerance (e.g., 'transfrormers attenshun' -> 'Transformers and Attention')
        self.matching_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 4),
            sublinear_tf=True,
            lowercase=True,
        )
        if not self.corpus_texts:
            self.matching_matrix = None
            self.word_vectorizer = None
            return

        self.matching_matrix = self.matching_vectorizer.fit_transform(self.corpus_texts)

        # 2. Word Vectorizer: For human-readable term weights in the workflow display
        self.word_vectorizer = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            sublinear_tf=True,
            lowercase=True,
            token_pattern=r"\b\w+\b",
        )
        self.word_vectorizer.fit(self.corpus_texts)

    def get_query_terms_and_weights(self, query_text: str) -> list[dict]:
        """
        Extracts the non-zero TF-IDF terms for a user query and returns their weights.
        Used directly in the Text Processing timeline view.
        """
        cleaned = clean_text(query_text)
        if not cleaned or self.word_vectorizer is None:
            return []

        try:
            query_vec = self.word_vectorizer.transform([cleaned])
            feature_names = self.word_vectorizer.get_feature_names_out()

            non_zero_indices = query_vec.nonzero()[1]
            terms = []
            for idx in non_zero_indices:
                term = feature_names[idx]
                weight = float(query_vec[0, idx])
                terms.append({"term": term, "weight": round(weight, 4)})

            terms.sort(key=lambda x: x["weight"], reverse=True)
            return terms
        except Exception:
            return []

    def retrieve(self, query_text: str, threshold: float = 0.30) -> dict:
        """
        Finds the closest matching question from the knowledge base using cosine similarity.
        Returns:
          {
            "entry": entry dict or None,
            "topic": str,
            "matched_question": str,
            "similarity": float,
            "is_above_threshold": bool,
            "runner_up_topics": list[str],
            "query_terms": list[dict]
          }
        """
        cleaned = clean_text(query_text)
        query_terms = self.get_query_terms_and_weights(query_text)

        if not cleaned or self.matching_matrix is None:
            return {
                "entry": None,
                "topic": "Unknown",
                "matched_question": "None",
                "similarity": 0.0,
                "is_above_threshold": False,
                "runner_up_topics": [],
                "query_terms": [],
            }

        # Vectorize query using subword character n-grams
        query_vec = self.matching_vectorizer.transform([cleaned])

        # Compute cosine similarity against all corpus vectors
        sim_scores = cosine_similarity(query_vec, self.matching_matrix).flatten()

        # Aggregate max similarity per knowledge base entry
        entry_scores = {}
        best_match_q_per_entry = {}

        for score, meta in zip(sim_scores, self.corpus_metadata):
            e_idx = meta["entry_idx"]
            if e_idx not in entry_scores or score > entry_scores[e_idx]:
                entry_scores[e_idx] = score
                best_match_q_per_entry[e_idx] = meta["matched_question"]

        # Sort entries by score descending
        sorted_entries = sorted(entry_scores.items(), key=lambda x: x[1], reverse=True)

        if not sorted_entries:
            return {
                "entry": None,
                "topic": "Unknown",
                "matched_question": "None",
                "similarity": 0.0,
                "is_above_threshold": False,
                "runner_up_topics": [],
                "query_terms": query_terms,
            }

        best_e_idx, best_sim = sorted_entries[0]
        best_entry = self.entries[best_e_idx]
        best_matched_q = best_match_q_per_entry[best_e_idx]

        # Extract top 2 runner-up topics
        runner_ups = []
        for idx, _ in sorted_entries[1:3]:
            runner_ups.append(self.entries[idx]["topic"])

        is_above_threshold = bool(best_sim >= threshold)

        return {
            "entry": best_entry,
            "topic": best_entry["topic"],
            "matched_question": best_matched_q,
            "similarity": round(float(best_sim), 4),
            "is_above_threshold": is_above_threshold,
            "runner_up_topics": runner_ups,
            "query_terms": query_terms,
        }


# Singleton instance for efficient retrieval across requests
_retriever_instance = None


def reload_retriever():
    """Rebuild the knowledge-base retrieval index without restarting the server."""
    global _retriever_instance
    _retriever_instance = KnowledgeRetriever()
    return _retriever_instance


def set_retriever(retriever):
    """Replace the shared retrieval index after a validated knowledge-base update."""
    global _retriever_instance
    _retriever_instance = retriever
    return _retriever_instance


def get_retriever():
    """Returns singleton KnowledgeRetriever instance."""
    global _retriever_instance
    if _retriever_instance is None:
        _retriever_instance = KnowledgeRetriever()
    return _retriever_instance

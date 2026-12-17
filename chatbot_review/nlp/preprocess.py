"""
Text Preprocessing Module (nlp/preprocess.py)
--------------------------------------------
Implements foundational Natural Language Processing (NLP) preprocessing steps using NLTK:
1. Lowercasing and text cleaning
2. Word tokenization
3. Stop-word removal (filtering non-informative words like 'is', 'the', 'at')
4. Lemmatization (reducing words to their dictionary root forms, e.g., 'running' -> 'run')

Why this matters for students to explain:
Raw text contains variations, punctuation, and common filler words that introduce noise.
Preprocessing converts noisy raw strings into a clean, normalized lexical representation
that boosts the accuracy of TF-IDF feature extraction and intent classification.
"""

import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Ensure required NLTK resources are available
for resource in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]:
    try:
        nltk.data.find(f"tokenizers/{resource}" if "punkt" in resource else f"corpora/{resource}")
    except LookupError:
        try:
            nltk.download(resource, quiet=True)
        except Exception:
            pass

# Initialize lemmatizer and stop words set
try:
    STOP_WORDS = set(stopwords.words("english"))
except Exception:
    STOP_WORDS = {
        "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your",
        "yours", "yourself", "yourselves", "he", "him", "his", "himself", "she",
        "her", "hers", "herself", "it", "its", "itself", "they", "them", "their",
        "theirs", "themselves", "what", "which", "who", "whom", "this", "that",
        "these", "can","those", "am", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "having", "do", "does", "did", "doing", "a", "an",
        "the", "and", "but", "if", "or", "because", "as", "until", "while", "of",
        "at", "by", "for", "with", "about", "against", "between", "into", "through",
        "during", "before", "after", "above", "below", "to", "from", "up", "down",
        "in", "out", "on", "off", "over", "under", "again", "further", "then",
        "once", "here", "there", "when", "where", "why", "how", "all", "any",
        "both", "each", "few", "more", "most", "other", "some", "such", "no",
        "nor", "not", "only", "own", "same", "so", "than", "too", "very", "can",
        "will", "just", "don", "should", "now"
    }

lemmatizer = WordNetLemmatizer()


def clean_text(text: str) -> str:
    """
    Cleans raw text:
    - Trims leading/trailing whitespace
    - Converts to lowercase
    - Replaces special symbols and excessive spaces with a single space
    """
    if not text:
        return ""
    # Convert to lowercase
    text = text.lower().strip()
    # Replace non-alphanumeric characters (except basic spacing) with space
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    # Collapse multiple spaces into one
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> list[str]:
    """
    Splits text into discrete word tokens.
    Uses NLTK word_tokenize with a regex-based fallback.
    """
    if not text:
        return []
    try:
        tokens = word_tokenize(text)
    except Exception:
        # Regex fallback: split by non-word characters
        tokens = re.findall(r"\b\w+\b", text)
    # Filter out empty or whitespace-only tokens
    return [t.strip() for t in tokens if t.strip()]


def remove_stopwords(tokens: list[str]) -> list[str]:
    """
    Filters out common grammatical English stop words from the token list.
    Retains domain-critical words.
    """
    return [t for t in tokens if t not in STOP_WORDS and len(t) > 1]


def lemmatize_tokens(tokens: list[str]) -> list[str]:
    """
    Lemmatizes each token using WordNetLemmatizer to resolve morphological base forms.
    (e.g., 'algorithms' -> 'algorithm', 'learning' -> 'learning' or 'learn').
    """
    result = []
    for token in tokens:
        try:
            # First try noun lemma
            lemma = lemmatizer.lemmatize(token, pos="n")
            # If unchanged, try verb lemma
            if lemma == token:
                lemma = lemmatizer.lemmatize(token, pos="v")
            result.append(lemma)
        except Exception:
            result.append(token)
    return result


def preprocess(text: str) -> dict:
    """
    Runs the complete preprocessing pipeline on an input string.
    Returns a dictionary detailing each intermediate stage:
      - original: The raw user input
      - cleaned: Lowercased and stripped of punctuation
      - tokens: Tokenized word list
      - no_stopwords: Tokens with stop words removed
      - lemmas: Normalized lemma list
      - processed_text: Space-joined lemmas ready for vectorization
    """
    original = text or ""
    cleaned = clean_text(original)
    tokens = tokenize(cleaned)
    no_stopwords = remove_stopwords(tokens)
    lemmas = lemmatize_tokens(no_stopwords)

    # If stop-word removal strips everything (e.g., "what is it"), preserve cleaned tokens
    final_tokens = lemmas if lemmas else tokens
    processed_text = " ".join(final_tokens)

    return {
        "original": original,
        "cleaned": cleaned,
        "tokens": tokens,
        "no_stopwords": no_stopwords,
        "lemmas": lemmas,
        "processed_text": processed_text,
    }

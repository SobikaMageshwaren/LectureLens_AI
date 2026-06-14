import json
import numpy as np
from pathlib import Path
from keybert import KeyBERT
from sklearn.metrics.pairwise import cosine_similarity


class FeatureExtractor:
    def __init__(self):
        print("🔄 Loading KeyBERT model...")
        self.kw_model = KeyBERT()  # uses sentence-transformers internally
        print("✅ Feature extractor ready!")

    # ==========================
    # 🔑 KEYWORD EXTRACTION
    # ==========================
    def extract_keywords(self, text, top_n=10):
        keywords = self.kw_model.extract_keywords(
            text,
            keyphrase_ngram_range=(1, 3),  # 👈 bigger phrases
            stop_words='english',
            use_maxsum=True,               # 👈 avoids repetition
            nr_candidates=20,
            top_n=top_n
        )
        return [kw[0] for kw in keywords]

    # ==========================
    # 🧠 TOPIC EXTRACTION
    # ==========================
    def extract_topics(self, keywords, num_topics=5):
        # Simple grouping: take top keywords as topics
        return keywords[:num_topics]

    # ==========================
    # ⭐ IMPORTANT SENTENCE SCORING
    # ==========================
    def rank_sentences(self, sentences, embeddings, top_k=5):
        # Compute centroid (average meaning)
        centroid = np.mean(embeddings, axis=0).reshape(1, -1)

        # Compute similarity of each sentence to centroid
        scores = cosine_similarity(embeddings, centroid).flatten()

        # Rank sentences
        ranked_indices = np.argsort(scores)[::-1]

        important_sentences = [sentences[i] for i in ranked_indices[:top_k]]

        return important_sentences, scores.tolist()

    # ==========================
    # 💾 SAVE OUTPUT
    # ==========================
    def save_output(self, result, output_dir="output"):
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)

        with open(output_path / "features.json", "w", encoding="utf-8") as f:
            json.dump(result, f, indent=4, ensure_ascii=False)

        print("💾 Feature extraction output saved!")

    # ==========================
    # 🚀 MAIN PIPELINE
    # ==========================
    def process(self, sentences, embeddings):
        print("🔍 Extracting features...")

        full_text = " ".join(sentences)

        keywords = self.extract_keywords(full_text)
        topics = self.extract_topics(keywords)
        important_sentences, scores = self.rank_sentences(sentences, embeddings)

        result = {
            "keywords": keywords,
            "topics": topics,
            "important_sentences": important_sentences,
            "sentence_scores": scores
        }

        self.save_output(result)
        return result


# ==========================
# 🔥 RUN SCRIPT
# ==========================
if __name__ == "__main__":
    # Load preprocessing output
    with open("D:/8 SEM LAB/NLP LAB/output/processed.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    sentences = data["sentences"]

    # Load embeddings
    embeddings = np.load("D:/8 SEM LAB/NLP LAB/output/embeddings.npy")

    extractor = FeatureExtractor()
    result = extractor.process(sentences, embeddings)

    print("\n📌 Keywords:", result["keywords"][:5])
    print("\n📌 Topics:", result["topics"])
    print("\n📌 Important Sentences:", result["important_sentences"])
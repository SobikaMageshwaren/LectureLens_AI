from sentence_transformers import SentenceTransformer
import numpy as np
import json
from pathlib import Path
import os
from dotenv import load_dotenv
load_dotenv()

os.environ["HUGGINGFACEHUB_API_TOKEN"] = os.getenv("HF_TOKEN")



class EncoderLayer:
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        print("🔄 Loading Encoder Model...")

        self.model = SentenceTransformer(
            model_name,
            use_auth_token=os.environ.get("HUGGINGFACEHUB_API_TOKEN")
        )

        print("✅ Encoder Model Loaded!")

    # ==========================
    # 🧠 Generate Embeddings
    # ==========================
    def generate_embeddings(self, sentences):
        print("⚙️ Generating embeddings...")

        embeddings = self.model.encode(
            sentences,
            convert_to_numpy=True,
            show_progress_bar=True
        )

        return embeddings

    # ==========================
    # 💾 Save Embeddings
    # ==========================
    def save_embeddings(self, embeddings, sentences, output_dir="output"):
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)

        np.save(output_path / "embeddings.npy", embeddings)

        data = []
        for sent, emb in zip(sentences, embeddings):
            data.append({
                "sentence": sent,
                "embedding": emb.tolist()
            })

        with open(output_path / "embeddings.json", "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, ensure_ascii=False)

        print(f"💾 Embeddings saved in {output_dir}")

    # ==========================
    # 🚀 MAIN PIPELINE
    # ==========================
    def process(self, sentences):
        embeddings = self.generate_embeddings(sentences)
        self.save_embeddings(embeddings, sentences)
        return embeddings


# ==========================
# 🔥 RUN
# ==========================
if __name__ == "__main__":
    with open("D:/8 SEM LAB/NLP LAB/output/processed.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    sentences = data["sentences"]

    encoder = EncoderLayer()
    embeddings = encoder.process(sentences)

    print("\n📌 Shape:", embeddings.shape)
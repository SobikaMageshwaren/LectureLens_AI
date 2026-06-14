import json
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


class Summarizer:
    def __init__(self):
        print("🔄 Loading Abstractive Model (T5)...")

        model_name = "t5-small"

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

        print("✅ Summarizer ready!")

    # ==========================
    # 🟡 EXTRACTIVE SUMMARY
    # ==========================
    def extractive_summary(self, important_sentences, top_n=3):
        return " ".join(important_sentences[:top_n])

    # ==========================
    # 🔵 SPLIT LONG TEXT
    # ==========================
    def split_text(self, text, max_words=300):
        words = text.split()
        chunks = []

        for i in range(0, len(words), max_words):
            chunks.append(" ".join(words[i:i + max_words]))

        return chunks

    # ==========================
    # 🔵 ABSTRACTIVE SUMMARY (NO PIPELINE)
    # ==========================
    def abstractive_summary(self, text):
        chunks = self.split_text(text)
        summaries = []

        for chunk in chunks:
            input_text = "summarize: " + chunk

            inputs = self.tokenizer.encode(
                input_text,
                return_tensors="pt",
                max_length=512,
                truncation=True
            )

            summary_ids = self.model.generate(
                inputs,
                max_length=100,
                min_length=30,
                length_penalty=2.0,
                num_beams=4,
                repetition_penalty=2.5,   # 🔥 REDUCES REPETITION
                early_stopping=True
            )

            summary = self.tokenizer.decode(
                summary_ids[0],
                skip_special_tokens=True
            )

            summaries.append(summary)

        # 🔥 FINAL CLEANING STEP
        final_summary = " ".join(summaries)

        # Remove repeated sentences
        unique_sentences = list(dict.fromkeys(final_summary.split(". ")))
        final_summary = ". ".join(unique_sentences)

        return final_summary
    # ==========================
    # 💾 SAVE OUTPUT
    # ==========================
    def save_output(self, result, output_dir="output"):
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)

        with open(output_path / "summary.json", "w", encoding="utf-8") as f:
            json.dump(result, f, indent=4, ensure_ascii=False)

        with open(output_path / "extractive_summary.txt", "w", encoding="utf-8") as f:
            f.write(result["extractive_summary"])

        with open(output_path / "abstractive_summary.txt", "w", encoding="utf-8") as f:
            f.write(result["abstractive_summary"])

        print("💾 Summaries saved!")

    # ==========================
    # 🚀 MAIN PIPELINE
    # ==========================
    def process(self, clean_text, important_sentences):
        print("📝 Generating summaries...")

        extractive = self.extractive_summary(important_sentences)
        abstractive = self.abstractive_summary(clean_text)

        result = {
            "extractive_summary": extractive,
            "abstractive_summary": abstractive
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

    clean_text = data["clean_text"]

    # Load feature extraction output
    with open("D:/8 SEM LAB/NLP LAB/PROJECT/output/features.json", "r", encoding="utf-8") as f:
        features = json.load(f)

    important_sentences = features["important_sentences"]

    summarizer = Summarizer()
    result = summarizer.process(clean_text, important_sentences)

    print("\n📌 Extractive Summary:\n", result["extractive_summary"])
    print("\n📌 Abstractive Summary:\n", result["abstractive_summary"])
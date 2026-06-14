import re
import regex as reg
import spacy
import nltk
import json
from nltk.tokenize import word_tokenize
from pathlib import Path

# Download NLTK tokenizer
nltk.download('punkt')

# ==========================
# ✅ LOAD SPACY + SENTENCIZER
# ==========================
nlp = spacy.load("xx_ent_wiki_sm")

if "parser" in nlp.pipe_names:
    nlp.remove_pipe("parser")

if "sentencizer" not in nlp.pipe_names:
    nlp.add_pipe("sentencizer")


# ==========================
# 🧠 PREPROCESSOR CLASS
# ==========================
class LecturePreprocessor:
    def __init__(self):
        self.filler_words = [
            "uh", "um", "you know", "like", "okay", "right",
            "so", "hmm"
        ]

    # ==========================
    # 📥 Load File
    # ==========================
    def load_file(self, file_path):
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()

    # ==========================
    # 🆕 Extract ONLY English Translation
    # ==========================
    def extract_english_translation(self, text):
        # Capture everything after "English Translation:"
        matches = re.findall(r"English Translation:\s*(.*)", text, re.IGNORECASE)

        # Join all matches (handles multiple segments)
        extracted_text = " ".join(matches)

        return extracted_text if extracted_text else text  # fallback if not found

    # ==========================
    # 🧹 Cleaning
    # ==========================
    def remove_timestamps(self, text):
        text = re.sub(r"\[\d{2}:\d{2}:\d{2}\]", "", text)
        text = re.sub(r"\d{2}:\d{2}:\d{2}", "", text)
        text = re.sub(r"\d{2}:\d{2}", "", text)
        return text

    def remove_metadata_noise(self, text):
        patterns = [
            r"detected language \w+",
            r"english translation",
            r"auto-generated transcript",
        ]
        for pattern in patterns:
            text = re.sub(pattern, "", text, flags=re.IGNORECASE)
        return text

    def remove_filler_words(self, text):
        for word in self.filler_words:
            text = re.sub(rf"\b{word}\b", "", text, flags=re.IGNORECASE)
        return text

    def clean_special_characters(self, text):
        text = reg.sub(r"[^\p{L}\p{N}\s.,!?।]", "", text)
        return text

    def normalize_text(self, text):
        text = re.sub(r"\s+", " ", text)
        return text.strip().lower()

    # ==========================
    # ✂️ Sentence Split
    # ==========================
    def sentence_split(self, text):
        try:
            doc = nlp(text)
            sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]

            if len(sentences) == 0:
                raise ValueError

        except Exception:
            sentences = re.split(r'[.!?।]', text)
            sentences = [s.strip() for s in sentences if s.strip()]

        return sentences

    # ==========================
    # 🔤 Tokenization
    # ==========================
    def tokenize(self, sentences):
        return [word_tokenize(sent) for sent in sentences]

    # ==========================
    # 💾 SAVE OUTPUT
    # ==========================
    def save_output(self, result, output_dir="output"):
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)

        with open(output_path / "processed.json", "w", encoding="utf-8") as f:
            json.dump(result, f, indent=4, ensure_ascii=False)

        with open(output_path / "clean_text.txt", "w", encoding="utf-8") as f:
            f.write(result["clean_text"])

        with open(output_path / "sentences.txt", "w", encoding="utf-8") as f:
            for sent in result["sentences"]:
                f.write(sent + "\n")

        print(f"\n💾 Output saved in folder: {output_dir}")

    # ==========================
    # 🚀 MAIN PIPELINE
    # ==========================
    def process_file(self, file_path):
        print("📥 Loading transcript...")
        raw_text = self.load_file(file_path)

        print("🎯 Extracting English translation...")
        text = self.extract_english_translation(raw_text)

        print("🧹 Cleaning text...")
        text = self.remove_timestamps(text)
        text = self.remove_metadata_noise(text)
        text = self.remove_filler_words(text)
        text = self.clean_special_characters(text)
        text = self.normalize_text(text)

        print("✂️ Structuring text...")
        sentences = self.sentence_split(text)
        tokens = self.tokenize(sentences)

        print("✅ Preprocessing complete!")

        result = {
            "raw_text": raw_text,
            "clean_text": text,
            "sentences": sentences,
            "tokens": tokens
        }

        self.save_output(result)
        return result


# ==========================
# 🔥 RUN SCRIPT
# ==========================
if __name__ == "__main__":
    file_path = "D:/8 SEM LAB/NLP LAB/audio_transcription.txt"

    processor = LecturePreprocessor()
    result = processor.process_file(file_path)

    print("\n📌 SAMPLE OUTPUT:")
    print("\nClean Text:\n", result["clean_text"][:300])
    print("\nSentences:\n", result["sentences"][:5])
    print("\nTokens:\n", result["tokens"][:2])
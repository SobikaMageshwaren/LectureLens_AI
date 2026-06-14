# ==============================
# 🌐 MAIN NLP PIPELINE + GROQ MULTILINGUAL AI SYSTEM
# ==============================

import os
from pathlib import Path
import re
import regex as reg
import json
from typing import Tuple

import nltk
nltk.download('punkt')
from nltk.tokenize import word_tokenize, sent_tokenize

import yt_dlp
from pydub import AudioSegment
import whisper
from langdetect import detect

import numpy as np
from sentence_transformers import SentenceTransformer
from keybert import KeyBERT
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from dotenv import load_dotenv

# Groq Imports
import re
from deep_translator import GoogleTranslator
from gtts import gTTS

try:
    from groq import Groq
except ImportError:
    raise ImportError("Install Groq SDK: pip install groq")

# ==============================
# 🌍 CONFIG
# ==============================
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY missing in .env")
groq_client = Groq(api_key=GROQ_API_KEY)

LANG_MAP = {"en": "English", "hi": "Hindi", "ta": "Tamil", "te": "Telugu"}
LANG_PROMPTS = {"en": "Ask your question:", "hi": "अपना प्रश्न पूछें:", 
                "ta": "உங்கள் கேள்வியை கேளுங்கள்:", "te": "మీ ప్రశ్న అడగండి:"}

OUTPUT_DIR = Path("pipeline_output")
OUTPUT_DIR.mkdir(exist_ok=True)

# ==============================
# 🔹 AUDIO FUNCTIONS
# ==============================
def download_audio(url, output_name="input_audio"):
    ydl_opts = {
        'format': 'bestaudio/best',
        'outtmpl': str(OUTPUT_DIR / f'{output_name}.%(ext)s'),
        'quiet': False
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        downloaded_file = ydl.prepare_filename(info)
    print(f"✅ Downloaded file: {downloaded_file}")
    return downloaded_file

def convert_to_wav(input_file, output_file="audio.wav"):
    output_path = OUTPUT_DIR / output_file
    audio = AudioSegment.from_file(input_file)
    audio.export(output_path, format="wav")
    print(f"✅ Converted to WAV: {output_path}")
    return output_path

# ==============================
# 🔹 WHISPER STT
# ==============================
def speech_to_text_with_lang(audio_path: str, model_size="base", translate=False):
    model_whisper = whisper.load_model(model_size)
    task = "translate" if translate else "transcribe"
    print(f"🎤 Transcribing audio with task='{task}' ...")
    result = model_whisper.transcribe(str(audio_path), task=task)
    text = result["text"].strip()

    detected_lang = detect(text)
    original_text = text if not translate else None
    english_text = text if translate else None

    output_file = OUTPUT_DIR / (Path(audio_path).stem + "_transcription.txt")
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(f"Detected Language: {detected_lang}\n\n")
        if original_text: f.write("Original Transcript:\n" + original_text + "\n\n")
        if english_text: f.write("English Translation:\n" + english_text + "\n")
    print(f"💾 Transcription saved to {output_file}")
    return str(output_file), detected_lang, original_text, english_text

# ==============================
# 🔹 PREPROCESSOR
# ==============================
class LecturePreprocessor:
    def __init__(self):
        self.filler_words = ["uh", "um", "you know", "like", "okay", "right", "so", "hmm"]

    def load_file(self, file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()

    def extract_english_translation(self, text):
        matches = re.findall(r"English Translation:\s*(.*)", text, re.IGNORECASE)
        return " ".join(matches) if matches else text

    def remove_timestamps(self, text):
        text = re.sub(r"\[\d{2}:\d{2}:\d{2}\]", "", text)
        text = re.sub(r"\d{2}:\d{2}:\d{2}", "", text)
        text = re.sub(r"\d{2}:\d{2}", "", text)
        return text

    def remove_metadata_noise(self, text):
        patterns = [r"detected language \w+", r"english translation", r"auto-generated transcript"]
        for pattern in patterns:
            text = re.sub(pattern, "", text, flags=re.IGNORECASE)
        return text

    def remove_filler_words(self, text):
        for word in self.filler_words:
            text = re.sub(rf"\b{word}\b", "", text, flags=re.IGNORECASE)
        return text

    def clean_special_characters(self, text):
        return reg.sub(r"[^\p{L}\p{N}\s.,!?।]", "", text)

    def normalize_text(self, text):
        return re.sub(r"\s+", " ", text).strip().lower()

    def sentence_split(self, text):
        return [s.strip() for s in sent_tokenize(text) if s.strip()]

    def tokenize(self, sentences):
        return [word_tokenize(sent) for sent in sentences]

    def save_output(self, result):
        with open(OUTPUT_DIR / "processed.json", "w", encoding="utf-8") as f:
            json.dump(result, f, indent=4, ensure_ascii=False)
        with open(OUTPUT_DIR / "clean_text.txt", "w", encoding="utf-8") as f:
            f.write(result["clean_text"])
        with open(OUTPUT_DIR / "sentences.txt", "w", encoding="utf-8") as f:
            for sent in result["sentences"]:
                f.write(sent + "\n")
        print("💾 Preprocessing output saved")

    def process_file(self, file_path):
        raw_text = self.load_file(file_path)
        text = self.extract_english_translation(raw_text)
        text = self.remove_timestamps(text)
        text = self.remove_metadata_noise(text)
        text = self.remove_filler_words(text)
        text = self.clean_special_characters(text)
        text = self.normalize_text(text)
        sentences = self.sentence_split(text)
        tokens = self.tokenize(sentences)
        result = {"raw_text": raw_text, "clean_text": text, "sentences": sentences, "tokens": tokens}
        self.save_output(result)
        return result

# ==============================
# 🔹 ENCODER
# ==============================
class EncoderLayer:
    def __init__(self):
        print("🔄 Loading Encoder Model...")
        self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        print("✅ Encoder Model Loaded!")

    def process(self, sentences):
        print("⚙️ Generating embeddings...")
        embeddings = self.model.encode(sentences, convert_to_numpy=True)
        np.save(OUTPUT_DIR / "embeddings.npy", embeddings)
        return embeddings

# ==============================
# 🔹 FEATURE EXTRACTION
# ==============================
class FeatureExtractor:
    def __init__(self):
        self.kw_model = KeyBERT()

    def process(self, sentences, embeddings):
        full_text = " ".join(sentences)
        keywords = [kw[0] for kw in self.kw_model.extract_keywords(full_text, top_n=10)]
        centroid = np.mean(embeddings, axis=0).reshape(1, -1)
        scores = cosine_similarity(embeddings, centroid).flatten()
        ranked = np.argsort(scores)[::-1]
        important_sentences = [sentences[i] for i in ranked[:5]]
        result = {"keywords": keywords, "important_sentences": important_sentences}
        with open(OUTPUT_DIR / "features.json", "w") as f:
            json.dump(result, f, indent=4)
        return result

# ==============================
# 🔹 SUMMARIZER
# ==============================
class Summarizer:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained("t5-small")
        self.model = AutoModelForSeq2SeqLM.from_pretrained("t5-small")

    def process(self, clean_text, important_sentences):
        extractive = " ".join(important_sentences[:3])
        input_text = "summarize: " + clean_text[:1000]
        inputs = self.tokenizer.encode(input_text, return_tensors="pt", truncation=True)
        summary_ids = self.model.generate(inputs, max_length=120)
        abstractive = self.tokenizer.decode(summary_ids[0], skip_special_tokens=True)
        result = {"extractive_summary": extractive, "abstractive_summary": abstractive}
        with open(OUTPUT_DIR / "summary.json", "w") as f:
            json.dump(result, f, indent=4)
        return result

# ==============================
# 🔹 GROQ AI INTERACTIVE SYSTEM
# ==============================
class GroqAI:
    def __init__(self, lang="en"):
        self.lang = lang
        self.lang_name = LANG_MAP.get(lang, "English")
        self.context = ""
        print(f"\n🌍 Language set to: {self.lang_name}")

    def groq_generate(self, prompt: str):
        messages = [
            {"role": "system", "content": f"You generate content in {self.lang_name}. Never output anything else."},
            {"role": "user", "content": prompt}
        ]
        res = groq_client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=messages,
            temperature=0.3
        )
        return res.choices[0].message.content

    def prepare_context(self, clean_text):
        self.context = clean_text

    def generate_notes(self):
        return self.groq_generate(f"Generate concise bullet point notes from the following text:\n{self.context}")

    def generate_qa(self):
        return self.groq_generate(f"Generate 5 important question and answer pairs based on:\n{self.context}")

    def generate_revision(self):
        return self.groq_generate(f"Generate 5 quick revision points:\n{self.context}")

    def generate_definitions(self):
        return self.groq_generate(f"Give clear definitions relevant to the content")

    def generate_examples(self):
        return self.groq_generate(f"Give 3 illustrative examples related to the content")

    def generate_levels(self):
        return self.groq_generate(f"Explain the topic in Beginner, Intermediate, Advanced levels")

    def chat_answer(self, question):
        return self.groq_generate(f"Context:\n{self.context}\n\nQuestion:\n{question}")

    def generate_quiz(self):
        prompt = f"""
STRICT RULES:
- Output EXACTLY 5 MCQs
- Use only options A-D
- Language must be {self.lang_name.upper()}
- No explanations

Format:
Q1. ...
A) ...
B) ...
C) ...
D) ...
Answer: X

Context:
{self.context}
"""
        return self.groq_generate(prompt)

    def parse_mcqs(self, quiz_text):
        pattern = re.findall(
            r"Q\d+\.\s*(.*?)\nA\)\s*(.*?)\nB\)\s*(.*?)\nC\)\s*(.*?)\nD\)\s*(.*?)\nAnswer:\s*([ABCD])",
            quiz_text,
            re.DOTALL
        )
        results = []
        for item in pattern:
            q, A, B, C, D, correct = item
            results.append({"question": q.strip(),
                            "options": {"A": A.strip(), "B": B.strip(), "C": C.strip(), "D": D.strip()},
                            "answer": correct})
        return results

    def run_quiz(self):
        quiz_text = self.generate_quiz()
        mcqs = self.parse_mcqs(quiz_text)
        score = 0
        print("\n🎯 QUIZ START\n")
        for i, q in enumerate(mcqs, 1):
            print(f"Q{i}. {q['question']}")
            for key, option in q["options"].items():
                print(f"{key}) {option}")
            ans = input("Your answer (A/B/C/D): ").strip().upper()
            if ans == q["answer"]:
                print("✅ Correct")
                score += 1
            else:
                print(f"❌ Wrong — Correct: {q['answer']}")
            print()
        print(f"🏆 Final Score: {score}/{len(mcqs)}")
        with open(OUTPUT_DIR / "quiz.json", "w", encoding="utf-8") as f:
            json.dump(mcqs, f, indent=4, ensure_ascii=False)
        return score

    def save_output(self, notes, qa, revision, definitions, examples, levels):
        with open(OUTPUT_DIR / "notes.txt", "w", encoding="utf-8") as f: f.write(notes)
        with open(OUTPUT_DIR / "qa_pairs.txt", "w", encoding="utf-8") as f: f.write(qa)
        with open(OUTPUT_DIR / "revision.txt", "w", encoding="utf-8") as f: f.write(revision)
        with open(OUTPUT_DIR / "definitions.txt", "w", encoding="utf-8") as f: f.write(definitions)
        with open(OUTPUT_DIR / "examples.txt", "w", encoding="utf-8") as f: f.write(examples)
        with open(OUTPUT_DIR / "levels.txt", "w", encoding="utf-8") as f: f.write(levels)
        print("\n💾 All Groq outputs saved in 'pipeline_output/' folder.")

# ==============================
# 🔹 PIPELINE EXECUTION
# ==============================
def main_pipeline(url, lang="en"):
    downloaded = download_audio(url)
    wav = convert_to_wav(downloaded)
    transcription_file, _, _, _ = speech_to_text_with_lang(wav)

    processor = LecturePreprocessor()
    processed = processor.process_file(transcription_file)

    encoder = EncoderLayer()
    embeddings = encoder.process(processed["sentences"])

    extractor = FeatureExtractor()
    features = extractor.process(processed["sentences"], embeddings)

    summarizer = Summarizer()
    summaries = summarizer.process(processed["clean_text"], features["important_sentences"])

    print("\n📝 Extractive Summary:\n", summaries["extractive_summary"])
    print("\n📝 Abstractive Summary:\n", summaries["abstractive_summary"])

    # Run Groq AI system
    ai = GroqAI(lang)
    ai.prepare_context(processed["clean_text"])

    notes = ai.generate_notes()
    qa_pairs = ai.generate_qa()
    revision = ai.generate_revision()
    definitions = ai.generate_definitions()
    examples = ai.generate_examples()
    levels = ai.generate_levels()

    print("\n📝 Notes:\n", notes)
    print("\n❓ QA Pairs:\n", qa_pairs)
    print("\n🔄 Revision Points:\n", revision)

    ai.save_output(notes, qa_pairs, revision, definitions, examples, levels)

    print("\n💬 Chat Mode — Ask questions based on content:")
    while True:
        q = input(f"{LANG_PROMPTS.get(lang)} ").strip()
        if q.lower() in ["exit", "quit"]: break
        ans = ai.chat_answer(q)
        print("\n📌 Answer:\n", ans)

    ai.run_quiz()

# ==============================
# 🔹 MAIN EXECUTION
# ==============================
if __name__ == "__main__":
    video_url = input("🎯 Enter video/audio URL: ").strip()
    user_lang = input("🌐 Enter language code for AI content (en/hi/ta/te): ").strip().lower()
    main_pipeline(video_url, user_lang)
# ==============================
# MULTILINGUAL GPT DECODER (FINAL USER-AWARE)
# ==============================
import json
import requests
from pathlib import Path
from gtts import gTTS
from deep_translator import GoogleTranslator

# ==============================
# 🌍 LANGUAGE CONFIG
# ==============================
LANG_MAP = {
    "en": "english",
    "ta": "tamil",
    "hi": "hindi",
    "te": "telugu"
}

# Prompts in native languages
LANG_PROMPTS = {
    "en": "Ask your question: ",
    "ta": "உங்கள் கேள்வியை கேளுங்கள்: ",
    "hi": "अपना प्रश्न पूछें: ",
    "te": "మీ ప్రశ్న అడగండి: "
}

LANG_NAMES = {
    "en": "English",
    "ta": "Tamil",
    "hi": "Hindi",
    "te": "Telugu"
}


class GPTDecoder:
    def __init__(self, model="phi3", user_lang="en"):
        self.model = model
        self.url = "http://localhost:11434/api/generate"
        self.user_lang = user_lang

        print(f"✅ Model: {model}")
        print(f"🌍 Language: {LANG_NAMES.get(user_lang)}")

    # ==========================
    # 🌍 CHUNK TRANSLATION
    # ==========================
    def chunk_text(self, text, max_chars=4000):
        return [text[i:i + max_chars] for i in range(0, len(text), max_chars)]

    def translate_to_english(self, text):
        if self.user_lang == "en":
            return text

        chunks = self.chunk_text(text)
        result = []
        for chunk in chunks:
            try:
                result.append(GoogleTranslator(source='auto', target='en').translate(chunk))
            except:
                result.append(chunk)
        return " ".join(result)

    def translate_from_english(self, text):
        if self.user_lang == "en":
            return text

        chunks = self.chunk_text(text)
        result = []
        for chunk in chunks:
            try:
                result.append(GoogleTranslator(source='en', target=self.user_lang).translate(chunk))
            except:
                result.append(chunk)
        return " ".join(result)

    # ==========================
    # 🧠 CORE GENERATION
    # ==========================
    def generate(self, prompt):
        response = requests.post(
            self.url,
            json={"model": self.model, "prompt": prompt, "stream": False}
        )
        return response.json()["response"]

    # ==========================
    # 🎯 GENERATORS (ALL LANG SAFE)
    # ==========================
    def generate_notes(self, summary):
        prompt = f"Convert into bullet-point notes:\n{self.translate_to_english(summary)}"
        return self.translate_from_english(self.generate(prompt))

    def generate_qa(self, summary):
        prompt = f"Generate 5 important Q&A pairs:\n{self.translate_to_english(summary)}"
        return self.translate_from_english(self.generate(prompt))

    def generate_quiz(self, summary):
        prompt = f"Generate 5 MCQs with answers:\n{self.translate_to_english(summary)}"
        return self.translate_from_english(self.generate(prompt))

    def answer_query(self, query, summary):
        prompt = f"""
        Answer in structured format:
        Definition, Explanation, Example, Applications.

        Context:
        {self.translate_to_english(summary)}

        Question:
        {self.translate_to_english(query)}
        """
        return self.translate_from_english(self.generate(prompt))

    def explain_levels(self, summary):
        prompt = f"Explain topic in Beginner, Intermediate, Advanced:\n{self.translate_to_english(summary)}"
        return self.translate_from_english(self.generate(prompt))

    def generate_revision(self, summary):
        prompt = f"Give 5 revision points:\n{self.translate_to_english(summary)}"
        return self.translate_from_english(self.generate(prompt))

    # ==========================
    # 🔊 TTS
    # ==========================
    def text_to_speech(self, text):
        filename = "pipeline_output/output_audio.mp3"
        gTTS(text=text, lang=self.user_lang).save(filename)
        print(f"🔊 Audio saved: {filename}")

    # ==========================
    # 💾 SAVE
    # ==========================
    def save_output(self, result):
        path = Path("pipeline_output")
        path.mkdir(exist_ok=True)

        with open(path / "decoder_output.json", "w", encoding="utf-8") as f:
            json.dump(result, f, indent=4, ensure_ascii=False)

    # ==========================
    # 🚀 PROCESS
    # ==========================
    def process(self, query, summary):
        print("🤖 Running Decoder...")

        notes = self.generate_notes(summary)
        qa = self.generate_qa(summary)
        quiz = self.generate_quiz(summary)
        answer = self.answer_query(query, summary)
        explanation = self.explain_levels(summary)
        revision = self.generate_revision(summary)

        result = {
            "notes": notes,
            "qa_pairs": qa,
            "quiz": quiz,
            "answer": answer,
            "level_explanation": explanation,
            "revision": revision
        }

        self.save_output(result)

        combined = f"{notes}\n\n{answer}\n\n{revision}"
        self.text_to_speech(combined)

        return result


# ==============================
# 🔥 USER INTERACTION (FIXED)
# ==============================
if __name__ == "__main__":

    # Load summary
    with open("pipeline_output/summary.json", "r", encoding="utf-8") as f:
        summary = json.load(f)["abstractive_summary"]

    # 🔥 STEP 1: Ask language FIRST
    print("\n🌍 Choose your language:")
    print("1. English (en)")
    print("2. Tamil (ta)")
    print("3. Hindi (hi)")
    print("4. Telugu (te)")

    lang = input("Enter language code: ").strip().lower()

    if lang not in LANG_MAP:
        print("❌ Invalid choice, defaulting to English")
        lang = "en"

    # 🔥 STEP 2: Ask question in that language
    query_prompt = LANG_PROMPTS[lang]
    user_query = input(query_prompt)

    # 🔥 STEP 3: Run decoder
    decoder = GPTDecoder(user_lang=lang)
    result = decoder.process(user_query, summary)

    # 🔥 STEP 4: Output in SAME LANGUAGE
    print("\n📌 Notes:\n", result["notes"])
    print("\n📌 Answer:\n", result["answer"])
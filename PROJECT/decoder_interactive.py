# ==============================
# 🌍 GROQ MULTILINGUAL AI LEARNING SYSTEM
# ==============================

import os
import re
import json
from deep_translator import GoogleTranslator
from gtts import gTTS
from dotenv import load_dotenv

# Load Groq
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

try:
    from groq import Groq
except ImportError:
    raise ImportError("Install Groq SDK: pip install groq")

# ==============================
# 🌍 LANGUAGE CONFIG
# ==============================

LANG_MAP = {
    "en": "English",
    "hi": "Hindi",
    "ta": "Tamil",
    "te": "Telugu"
}

LANG_PROMPTS = {
    "en": "Ask your question:",
    "hi": "अपना प्रश्न पूछें:",
    "ta": "உங்கள் கேள்வியை கேளுங்கள்:",
    "te": "మీ ప్రశ్న అడగండి:"
}

# ==============================
# 🧠 GROQ CLIENT SETUP
# ==============================
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY missing in .env")

groq_client = Groq(api_key=GROQ_API_KEY)

# ==============================
# 🧪 MAIN CLASS
# ==============================

class GroqAI:
    def __init__(self, lang="en"):
        self.lang = lang
        self.lang_name = LANG_MAP.get(lang, "English")
        self.context = ""
        print(f"\n🌍 Language set to: {self.lang_name}")

    def groq_generate(self, prompt: str):
        """
        Single Groq API call returning text
        """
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

    # ==========================
    # 📘 Content Generators
    # ==========================
    def generate_notes(self):
        prompt = f"Generate concise bullet point notes from the following text:\n{self.context}"
        return self.groq_generate(prompt)

    def generate_qa(self):
        prompt = f"Generate 5 important question and answer pairs based on:\n{self.context}"
        return self.groq_generate(prompt)

    def generate_revision(self):
        prompt = f"Generate 5 quick revision points:\n{self.context}"
        return self.groq_generate(prompt)

    def generate_definitions(self):
        prompt = f"Give clear definitions relevant to the content"
        return self.groq_generate(prompt)

    def generate_examples(self):
        prompt = f"Give 3 illustrative examples related to the content"
        return self.groq_generate(prompt)

    def generate_levels(self):
        prompt = f"Explain the topic in Beginner, Intermediate, Advanced levels"
        return self.groq_generate(prompt)

    # ==========================
    # 💬 Chatbot (Answer Questions)
    # ==========================
    def chat_answer(self, question):
        prompt = f"""
Use the context below to answer the question accurately.

Context:
{self.context}

Question:
{question}
"""
        return self.groq_generate(prompt)

    # ==========================
    # 🎯 Quiz Generator + Evaluator
    # ==========================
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
        for i, item in enumerate(pattern, 1):
            q, A, B, C, D, correct = item
            results.append({
                "question": q.strip(),
                "options": {"A": A.strip(), "B": B.strip(), "C": C.strip(), "D": D.strip()},
                "answer": correct
            })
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
        # Save quiz
        os.makedirs("pipeline_output", exist_ok=True)
        with open("pipeline_output/quiz.json", "w", encoding="utf-8") as f:
            json.dump(mcqs, f, indent=4, ensure_ascii=False)

        return score

    # ==========================
    # 💾 Save Individual Results
    # ==========================
    def save_output(self, notes, qa, revision, definitions, examples, levels):
        os.makedirs("pipeline_output", exist_ok=True)
        with open("pipeline_output/notes.txt", "w", encoding="utf-8") as f:
            f.write(notes)
        with open("pipeline_output/qa_pairs.txt", "w", encoding="utf-8") as f:
            f.write(qa)
        with open("pipeline_output/revision.txt", "w", encoding="utf-8") as f:
            f.write(revision)
        with open("pipeline_output/definitions.txt", "w", encoding="utf-8") as f:
            f.write(definitions)
        with open("pipeline_output/examples.txt", "w", encoding="utf-8") as f:
            f.write(examples)
        with open("pipeline_output/levels.txt", "w", encoding="utf-8") as f:
            f.write(levels)
        print("\n💾 All outputs saved in 'pipeline_output/' folder.")

# ==============================
# 🧠 RUN PIPELINE
# ==============================
def load_pipeline(processed_path, summary_path):
    clean_text = json.load(open(processed_path, encoding="utf-8"))["clean_text"]
    summary = json.load(open(summary_path, encoding="utf-8"))["abstractive_summary"]
    return clean_text, summary

def run_system(processed_path, summary_path, lang="en"):
    clean_text, summary = load_pipeline(processed_path, summary_path)

    ai = GroqAI(lang)
    ai.prepare_context(clean_text)

    # Generate All Content
    notes = ai.generate_notes()
    qa_pairs = ai.generate_qa()
    revision = ai.generate_revision()
    definitions = ai.generate_definitions()
    examples = ai.generate_examples()
    levels = ai.generate_levels()

    # Display Notes, QA, Revision
    print("\n📝 Notes:\n", notes)
    print("\n❓ QA Pairs:\n", qa_pairs)
    print("\n🔄 Revision Points:\n", revision)

    # Save All
    ai.save_output(notes, qa_pairs, revision, definitions, examples, levels)

    # Chat Loop
    print("\n💬 Chat Mode — Ask questions based on content:")
    while True:
        q = input(f"{LANG_PROMPTS.get(lang)} ").strip()
        if q.lower() in ["exit", "quit"]:
            break
        ans = ai.chat_answer(q)
        print("\n📌 Answer:\n", ans)

    # Quiz
    ai.run_quiz()

# ==============================
# 🔥 MAIN
# ==============================
if __name__ == "__main__":
    processed_path = "pipeline_output/processed.json"
    summary_path = "pipeline_output/summary.json"

    lang = input("🌍 Language (en/hi/ta/te): ").strip().lower()

    run_system(processed_path, summary_path, lang)
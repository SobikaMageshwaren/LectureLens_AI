import json
import requests
from pathlib import Path
from gtts import gTTS
import os
import time

class GPTDecoder:
    def __init__(self, model="phi3"):
        self.model = model
        self.url = "http://localhost:11434/api/generate"
        print(f"✅ Using local model: {model}")

    # ==========================
    # 🧠 CORE GENERATION FUNCTION
    # ==========================
    def generate(self, prompt):
        response = requests.post(
            self.url,
            json={"model": self.model, "prompt": prompt, "stream": False}
        )
        return response.json()["response"]

    # ==========================
    # 📘 GENERATE NOTES
    # ==========================
    def generate_notes(self, summary):
        prompt = f"""
        Convert the following lecture summary into clean bullet-point notes:
        {summary}
        """
        return self.generate(prompt)

    # ==========================
    # ❓ GENERATE Q&A
    # ==========================
    def generate_qa(self, context):
        prompt = f"""
        Based on the lecture content below, generate 5 important question-answer pairs:
        {context}
        """
        return self.generate(prompt)

    # ==========================
    # 📝 GENERATE QUIZ
    # ==========================
    def generate_quiz(self, context):
        prompt = f"""
        Generate 5 MCQs with 4 options each and indicate the correct answer.
        {context}
        """
        return self.generate(prompt)

    # ==========================
    # 💬 STRUCTURED ANSWER
    # ==========================
    def answer_query(self, query, context):
        prompt = f"""
        Answer in a structured format:

        Definition:
        Explanation:
        Example:
        Applications:

        Context:
        {context}

        Question:
        {query}
        """
        return self.generate(prompt)

    # ==========================
    # 🧾 LEVEL-BASED EXPLANATION
    # ==========================
    def explain_levels(self, topic, context):
        prompt = f"""
        Explain '{topic}' in 3 levels:

        Beginner:
        Intermediate:
        Advanced:

        Use simple language.

        {context}
        """
        return self.generate(prompt)

    # ==========================
    # 🔁 QUICK REVISION
    # ==========================
    def generate_revision(self, summary):
        prompt = f"""
        Give 5 quick revision points from this:
        {summary}
        """
        return self.generate(prompt)

    # ==========================
    # 🔗 CONCEPT FLOW
    # ==========================
    def generate_flow(self, topic):
        prompt = f"""
        Explain the concept '{topic}' as a step-by-step flow using arrows (→).
        Example:
        Step1 → Step2 → Step3
        """
        return self.generate(prompt)

    # ==========================
    # 📌 ONE-LINE DEFINITIONS
    # ==========================
    def generate_definitions(self, topics):
        prompt = f"""
        Give one-line definitions for the following:
        {topics}
        """
        return self.generate(prompt)

    # ==========================
    # ✨ EXAMPLES FOR CONCEPTS
    # ==========================
    def generate_examples(self, concept):
        prompt = f"Provide 3 real-world examples explaining the concept '{concept}' clearly."
        return self.generate(prompt)

    # ==========================
    # 🔊 TEXT-TO-SPEECH
    # ==========================
    def text_to_speech(self, text, filename="output_audio.mp3", lang="en"):
        tts = gTTS(text=text, lang=lang)
        tts.save(filename)
        print(f"🔊 Audio saved as {filename}")

    # ==========================
    # 🎮 INTERACTIVE QUIZ
    # ==========================
    def interactive_quiz(self, quiz_text):
        print("\n🎯 Interactive Quiz Mode")
        questions = [q.strip() for q in quiz_text.split("\n\n") if q.strip()]
        score = 0

        for i, q in enumerate(questions, start=1):
            print(f"\nQuestion {i}:")
            lines = q.split("\n")
            question = lines[0]
            options = lines[1:-1]
            correct = lines[-1].split("✅ Correct Answer:")[-1].strip()

            print(question)
            for opt in options:
                print(opt)

            answer = input("Your answer: ").strip()
            if answer.lower() == correct.lower():
                print("✅ Correct!")
                score += 10
            else:
                print(f"❌ Incorrect. Correct answer: {correct}")

            time.sleep(0.5)

        print(f"\n🏆 Total Score: {score} / {len(questions)*10}")
        return score

    # ==========================
    # 💾 SAVE OUTPUT
    # ==========================
    def save_output(self, result, output_dir="output"):
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        with open(output_path / "decoder_output.json", "w", encoding="utf-8") as f:
            json.dump(result, f, indent=4, ensure_ascii=False)
        print("💾 Decoder output saved!")

    # ==========================
    # 🚀 MAIN PIPELINE
    # ==========================
    def process(self, query, clean_text, summary, interactive=True):
        print("🤖 Running GPT Decoder...")

        # Generate all components
        notes = self.generate_notes(summary)
        qa = self.generate_qa(clean_text)
        quiz = self.generate_quiz(clean_text)
        answer = self.answer_query(query, clean_text)
        explanation = self.explain_levels("Natural Language Processing", clean_text)
        revision = self.generate_revision(summary)
        flow = self.generate_flow("Natural Language Processing")
        definitions = self.generate_definitions("Tokenization, Stemming, Lemmatization, NLP")
        examples = self.generate_examples("Stemming, Lemmatization, POS Tagging")

        # Interactive quiz
        score = None
        if interactive:
            score = self.interactive_quiz(quiz)

        result = {
            "notes": notes,
            "qa_pairs": qa,
            "quiz": quiz,
            "answer": answer,
            "level_explanation": explanation,
            "revision": revision,
            "concept_flow": flow,
            "definitions": definitions,
            "examples": examples,
            "quiz_score": score
        }

        # Save JSON
        self.save_output(result)

        # Combine text for TTS
        combined_text = f"{notes}\n\n{qa}\n\n{answer}\n\n{explanation}\n\n{examples}"
        self.text_to_speech(combined_text, filename="output_audio.mp3", lang="en")

        return result


# ==========================
# 🔥 RUN SCRIPT
# ==========================
if __name__ == "__main__":
    # Load processed data
    with open("D:/8 SEM LAB/NLP LAB/output/processed.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    with open("D:/8 SEM LAB/NLP LAB/PROJECT/output/summary.json", "r", encoding="utf-8") as f:
        summary_data = json.load(f)

    clean_text = data["clean_text"]
    summary = summary_data["abstractive_summary"]
    user_query = "What is NLP and how does it work?"

    decoder = GPTDecoder()
    result = decoder.process(user_query, clean_text, summary, interactive=True)

    # Print outputs
    print("\n📌 NOTES:\n", result["notes"])
    print("\n📌 Q&A:\n", result["qa_pairs"])
    print("\n📌 QUIZ:\n", result["quiz"])
    print("\n📌 ANSWER:\n", result["answer"])
    print("\n📌 LEVEL EXPLANATION:\n", result["level_explanation"])
    print("\n📌 REVISION:\n", result["revision"])
    print("\n📌 FLOW:\n", result["concept_flow"])
    print("\n📌 DEFINITIONS:\n", result["definitions"])
    print("\n📌 EXAMPLES:\n", result["examples"])
    print("\n📌 QUIZ SCORE:\n", result["quiz_score"])
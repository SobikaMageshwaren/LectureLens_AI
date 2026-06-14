import os
import re
import json
import time
from pathlib import Path
from typing import Optional, Dict, List, Tuple

import streamlit as st
import nltk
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

try:
    from groq import Groq
except ImportError:
    st.error("❌ Install Groq SDK: pip install groq")
    st.stop()

# ==============================
# 📋 PAGE CONFIG & STYLING
# ==============================
st.set_page_config(
    page_title="🎓 LectureAI - Smart Learning Platform",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS - MINIMAL WHITE BOXES REMOVED
st.markdown("""
<style>
    * {
        margin: 0;
        padding: 0;
    }
    
    body {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    
    .main {
        background: #f8f9fa;
    }
    
    .header-title {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.2);
        text-align: center;
    }
    
    .header-title h1 {
        font-size: 2.5rem;
        margin-bottom: 0.5rem;
        font-weight: 800;
        color: #ffffff !important;
        text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.3);
    }
    
    .header-title p {
        font-size: 1.1rem;
        opacity: 1;
        color: #ffffff !important;
        font-weight: 600 !important;
    }
    
    /* NO WHITE BOXES */
    .section-card {
        background: transparent;
        padding: 0rem;
        border-radius: 0px;
        box-shadow: none;
        margin-bottom: 0rem;
        border-left: 0px;
    }
    
    .section-title {
        font-size: 1.5rem;
        font-weight: 800;
        color: #2d1b69 !important;
        margin-bottom: 1rem;
        text-shadow: 1px 1px 2px rgba(0, 0, 0, 0.1);
    }
    
    .success-box {
        background: #d4edda;
        color: #0b5314 !important;
        padding: 1.2rem;
        border-radius: 8px;
        margin: 1rem 0;
        border-left: 5px solid #28a745;
        font-weight: 700 !important;
        font-size: 1.05rem;
    }
    
    .info-box {
        background: #d1ecf1;
        color: #055160 !important;
        padding: 1.2rem;
        border-radius: 8px;
        margin: 1rem 0;
        border-left: 5px solid #0c5460;
        font-weight: 700 !important;
        font-size: 1.05rem;
    }
    
    .error-box {
        background: #f8d7da;
        color: #842029 !important;
        padding: 1.2rem;
        border-radius: 8px;
        margin: 1rem 0;
        border-left: 5px solid #f5c6cb;
        font-weight: 700 !important;
        font-size: 1.05rem;
    }
    
    .summary-box {
        background: #fffbea;
        color: #1a1a1a !important;
        padding: 1.5rem;
        border-radius: 10px;
        margin-bottom: 1rem;
        border-left: 5px solid #ff9800;
        font-weight: 600 !important;
        font-size: 1.02rem;
        line-height: 1.6;
    }
    
    .chat-bubble-user {
        background: #667eea;
        color: white !important;
        padding: 1rem 1.5rem;
        border-radius: 12px;
        margin-bottom: 1rem;
        margin-left: 2rem;
        text-align: right;
        font-weight: 600 !important;
        box-shadow: 0 2px 8px rgba(102, 126, 234, 0.3);
    }
    
    .chat-bubble-ai {
        background: #e8eef7;
        color: #1a1a1a !important;
        padding: 1rem 1.5rem;
        border-radius: 12px;
        margin-bottom: 1rem;
        margin-right: 2rem;
        border-left: 4px solid #667eea;
        font-weight: 600 !important;
        box-shadow: 0 2px 8px rgba(102, 126, 234, 0.2);
    }
    
    .quiz-question {
        background: #f0f4ff;
        color: #1a1a1a !important;
        padding: 1.5rem;
        border-radius: 10px;
        margin-bottom: 1rem;
        border-left: 5px solid #667eea;
        font-weight: 700 !important;
        font-size: 1.08rem;
    }
    
    .quiz-question strong {
        color: #2d1b69 !important;
        font-weight: 800 !important;
    }
    
    p, span, div, li {
        color: #1a1a1a !important;
        font-weight: 500 !important;
    }
    
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white !important;
        font-weight: 700 !important;
        padding: 0.75rem 2rem;
        border-radius: 8px;
        border: none;
        cursor: pointer;
        transition: all 0.3s ease;
        font-size: 1.05rem;
        text-shadow: 1px 1px 2px rgba(0, 0, 0, 0.2);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(102, 126, 234, 0.5);
        font-weight: 800 !important;
    }
    
    .stTextInput > div > div > input {
        border-radius: 8px;
        border: 2px solid #667eea !important;
        padding: 0.75rem;
        font-size: 1rem;
        font-weight: 600 !important;
        color: #1a1a1a !important;
        background-color: #ffffff !important;
    }
    
    .stSelectbox > div > div > select {
        border-radius: 8px;
        border: 2px solid #667eea !important;
        padding: 0.75rem;
        font-size: 1rem;
        font-weight: 600 !important;
        color: #1a1a1a !important;
        background-color: #ffffff !important;
    }
    
    label {
        color: #2d1b69 !important;
        font-weight: 700 !important;
        font-size: 1.02rem !important;
    }
    
    h1, h2, h3, h4, h5, h6 {
        color: #2d1b69 !important;
        font-weight: 800 !important;
    }
    
    .stTabs [role="tab"] {
        color: #2d1b69 !important;
        font-weight: 700 !important;
    }
    
    .stTabs [role="tab"][aria-selected="true"] {
        color: #667eea !important;
        font-weight: 800 !important;
    }
</style>
""", unsafe_allow_html=True)

# ==============================
# 🔧 CONFIGURATION
# ==============================
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    st.error("❌ GROQ_API_KEY not found in .env file")
    st.stop()

try:
    groq_client = Groq(api_key=GROQ_API_KEY)
except Exception as e:
    st.error(f"❌ Failed to initialize Groq client: {str(e)}")
    st.stop()

nltk.download('punkt', quiet=True)

OUTPUT_DIR = Path("pipeline_output")
OUTPUT_DIR.mkdir(exist_ok=True)

LANG_MAP = {
    "en": "English",
    "hi": "Hindi",
    "ta": "Tamil",
    "te": "Telugu",
    "es": "Spanish",
    "fr": "French"
}

LANG_PROMPTS = {
    "en": "Ask your question:",
    "hi": "अपना प्रश्न पूछें:",
    "ta": "உங்கள் கேள்வியை கேளுங்கள்:",
    "te": "మీ ప్రశ్న అడగండి:",
    "es": "Haz tu pregunta:",
    "fr": "Posez votre question:"
}

# ==============================
# 📦 SESSION STATE
# ==============================
if "pipeline_state" not in st.session_state:
    st.session_state.pipeline_state = {
        "url": None,
        "language": "en",
        "transcription_file": None,
        "clean_text": None,
        "sentences": None,
        "embeddings": None,
        "features": None,
        "summaries": None,
        "chat_history": [],
        "quiz_data": None,
        "quiz_answers": {},
        "current_step": "input",
        "summary_language": "en"
    }

# ==============================
# 🔹 AUDIO FUNCTIONS
# ==============================
@st.cache_resource
def get_whisper_model(model_size="base"):
    return whisper.load_model(model_size)

def download_audio(url: str, output_name: str = "input_audio") -> Optional[str]:
    try:
        ydl_opts = {
            'format': 'bestaudio/best',
            'outtmpl': str(OUTPUT_DIR / f'{output_name}.%(ext)s'),
            'quiet': True,
            'no_warnings': True
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            downloaded_file = ydl.prepare_filename(info)
        return downloaded_file
    except Exception as e:
        st.error(f"❌ Failed to download audio: {str(e)}")
        return None

def convert_to_wav(input_file: str, output_file: str = "audio.wav") -> Optional[str]:
    try:
        output_path = OUTPUT_DIR / output_file
        audio = AudioSegment.from_file(input_file)
        audio.export(output_path, format="wav")
        return output_path
    except Exception as e:
        st.error(f"❌ Failed to convert audio: {str(e)}")
        return None

def speech_to_text_with_lang(audio_path: str, model_size: str = "base") -> Tuple[Optional[str], Optional[str], Optional[str]]:
    try:
        model_whisper = get_whisper_model(model_size)
        result = model_whisper.transcribe(str(audio_path), task="transcribe", language="en")
        text = result["text"].strip()
        detected_lang = detect(text)
        output_file = OUTPUT_DIR / (Path(audio_path).stem + "_transcription.txt")
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(f"Detected Language: {detected_lang}\n\n")
            f.write("Transcript:\n" + text + "\n")
        return str(output_file), detected_lang, text
    except Exception as e:
        st.error(f"❌ Speech-to-text failed: {str(e)}")
        return None, None, None

# ==============================
# 🔹 PREPROCESSOR
# ==============================
class LecturePreprocessor:
    def __init__(self):
        self.filler_words = ["uh", "um", "you know", "like", "okay", "right", "so", "hmm", "basically"]

    def load_file(self, file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()

    def remove_timestamps(self, text):
        text = re.sub(r"\[\d{2}:\d{2}:\d{2}\]", "", text)
        text = re.sub(r"\d{2}:\d{2}:\d{2}", "", text)
        return text

    def remove_metadata_noise(self, text):
        patterns = [r"detected language \w+", r"transcript"]
        for pattern in patterns:
            text = re.sub(pattern, "", text, flags=re.IGNORECASE)
        return text

    def remove_filler_words(self, text):
        for word in self.filler_words:
            text = re.sub(rf"\b{word}\b", "", text, flags=re.IGNORECASE)
        return text

    def clean_special_characters(self, text):
        return re.sub(r"[^\w\s.,!?।]", "", text)

    def normalize_text(self, text):
        return re.sub(r"\s+", " ", text).strip()

    def sentence_split(self, text):
        return [s.strip() for s in sent_tokenize(text) if s.strip()]

    def tokenize(self, sentences):
        return [word_tokenize(sent) for sent in sentences]

    def process_file(self, file_path):
        raw_text = self.load_file(file_path)
        text = self.remove_timestamps(raw_text)
        text = self.remove_metadata_noise(text)
        text = self.remove_filler_words(text)
        text = self.clean_special_characters(text)
        text = self.normalize_text(text)
        sentences = self.sentence_split(text)
        tokens = self.tokenize(sentences)
        return {
            "raw_text": raw_text,
            "clean_text": text,
            "sentences": sentences,
            "tokens": tokens
        }

# ==============================
# 🔹 ENCODER
# ==============================
@st.cache_resource
def get_sentence_transformer():
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

class EncoderLayer:
    def __init__(self):
        self.model = get_sentence_transformer()

    def process(self, sentences):
        embeddings = self.model.encode(sentences, convert_to_numpy=True)
        return embeddings

# ==============================
# 🔹 FEATURE EXTRACTOR
# ==============================
@st.cache_resource
def get_keybert_model():
    return KeyBERT()

class FeatureExtractor:
    def __init__(self):
        self.kw_model = get_keybert_model()

    def process(self, sentences, embeddings):
        full_text = " ".join(sentences)
        keywords = [kw[0] for kw in self.kw_model.extract_keywords(full_text, top_n=10)]
        centroid = np.mean(embeddings, axis=0).reshape(1, -1)
        scores = cosine_similarity(embeddings, centroid).flatten()
        ranked = np.argsort(scores)[::-1]
        important_sentences = [sentences[i] for i in ranked[:5]]
        return {
            "keywords": keywords,
            "important_sentences": important_sentences
        }

# ==============================
# 🔹 SUMMARIZER
# ==============================
@st.cache_resource
def get_summarizer_models():
    tokenizer = AutoTokenizer.from_pretrained("t5-small")
    model = AutoModelForSeq2SeqLM.from_pretrained("t5-small")
    return tokenizer, model

class Summarizer:
    def __init__(self):
        self.tokenizer, self.model = get_summarizer_models()

    def process(self, clean_text, important_sentences):
        extractive = " ".join(important_sentences[:3])
        input_text = "summarize: " + clean_text[:1000]
        inputs = self.tokenizer.encode(input_text, return_tensors="pt", truncation=True)
        summary_ids = self.model.generate(inputs, max_length=120)
        abstractive = self.tokenizer.decode(summary_ids[0], skip_special_tokens=True)
        return {
            "extractive_summary": extractive,
            "abstractive_summary": abstractive
        }

# ==============================
# 🔹 GROQ AI
# ==============================
class GroqAI:
    def __init__(self, lang: str = "en"):
        self.lang = lang
        self.lang_name = LANG_MAP.get(lang, "English")
        self.context = ""

    def groq_generate(self, prompt: str) -> str:
        try:
            messages = [
                {
                    "role": "system",
                    "content": f"You are a helpful educational assistant. Generate content in {self.lang_name}. Be concise and clear."
                },
                {"role": "user", "content": prompt}
            ]
            res = groq_client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=messages,
                temperature=0.3,
                max_tokens=1024
            )
            return res.choices[0].message.content
        except Exception as e:
            return f"⚠️ Error: {str(e)}"

    def prepare_context(self, clean_text: str):
        self.context = clean_text

    def generate_notes(self) -> str:
        prompt = f"Generate concise bullet point notes (5-7 points) from the following text:\n\n{self.context[:1500]}"
        return self.groq_generate(prompt)

    def generate_qa(self) -> str:
        prompt = f"Generate 5 important question and answer pairs based on:\n\n{self.context[:1500]}"
        return self.groq_generate(prompt)

    def generate_revision(self) -> str:
        prompt = f"Generate 5 quick revision/key points:\n\n{self.context[:1500]}"
        return self.groq_generate(prompt)

    def generate_definitions(self) -> str:
        prompt = f"Give clear definitions of key terms and concepts from:\n\n{self.context[:1500]}"
        return self.groq_generate(prompt)

    def generate_examples(self) -> str:
        prompt = f"Give 3 illustrative examples or case studies related to:\n\n{self.context[:1500]}"
        return self.groq_generate(prompt)

    def chat_answer(self, question: str) -> str:
        prompt = f"Based on the following content, answer the question:\n\nContent:\n{self.context[:1500]}\n\nQuestion:\n{question}"
        return self.groq_generate(prompt)

    def generate_quiz(self) -> str:
        prompt = f"""
Generate EXACTLY 5 MCQs with options A-D based on the content.
Use {self.lang_name.upper()}.
Format each as:
Q1. Question?
A) Option A
B) Option B
C) Option C
D) Option D
Answer: X

Content:
{self.context[:1500]}
"""
        return self.groq_generate(prompt)

    def parse_mcqs(self, quiz_text: str) -> List[Dict]:
        pattern = re.findall(
            r"Q(\d+)\.\s*(.*?)\nA\)\s*(.*?)\nB\)\s*(.*?)\nC\)\s*(.*?)\nD\)\s*(.*?)\nAnswer:\s*([ABCD])",
            quiz_text,
            re.DOTALL
        )
        results = []
        for item in pattern:
            q_num, question, opt_a, opt_b, opt_c, opt_d, answer = item
            results.append({
                "number": int(q_num),
                "question": question.strip(),
                "options": {
                    "A": opt_a.strip(),
                    "B": opt_b.strip(),
                    "C": opt_c.strip(),
                    "D": opt_d.strip()
                },
                "correct_answer": answer.strip()
            })
        return results

# ==============================
# 🎨 UI COMPONENTS
# ==============================
def render_header():
    st.markdown("""
    <div class="header-title">
        <h1>🎓 LectureAI</h1>
        <p>Smart Learning Platform - Transform Videos into Knowledge</p>
    </div>
    """, unsafe_allow_html=True)

def render_success_message(message: str):
    st.markdown(f'<div class="success-box">✅ {message}</div>', unsafe_allow_html=True)

def render_info_message(message: str):
    st.markdown(f'<div class="info-box">ℹ️ {message}</div>', unsafe_allow_html=True)

def render_error_message(message: str):
    st.markdown(f'<div class="error-box">❌ {message}</div>', unsafe_allow_html=True)

# ==============================
# 📄 INPUT & PROCESSING
# ==============================
def page_input():
    st.markdown('<h2 class="section-title">📹 Upload Your Content</h2>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([3, 1])
    with col1:
        video_url = st.text_input(
            "🔗 Enter Video/Audio URL",
            placeholder="https://www.youtube.com/watch?v=...",
            value=st.session_state.pipeline_state["url"] or ""
        )
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        st.button("✓ Validate URL", use_container_width=True)
    
    if video_url:
        st.session_state.pipeline_state["url"] = video_url
    
    st.markdown('<h2 class="section-title">🌍 Select Language for Content Generation</h2>', unsafe_allow_html=True)
    
    selected_lang = st.selectbox(
        "Language",
        options=list(LANG_MAP.keys()),
        format_func=lambda x: f"{LANG_MAP[x]} ({x})",
        index=list(LANG_MAP.keys()).index(st.session_state.pipeline_state["language"])
    )
    st.session_state.pipeline_state["language"] = selected_lang
    
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        if st.button("🚀 Process Video/Audio", use_container_width=True, type="primary"):
            if not video_url:
                render_error_message("Please enter a valid URL!")
                return
            process_pipeline(video_url, selected_lang)

def process_pipeline(url: str, lang: str):
    try:
        with st.spinner("📥 Downloading audio..."):
            downloaded = download_audio(url)
            if not downloaded:
                return
            time.sleep(1)
        
        with st.spinner("🔄 Converting to WAV..."):
            wav_file = convert_to_wav(downloaded)
            if not wav_file:
                return
            time.sleep(1)
        
        with st.spinner("🎤 Transcribing audio (this may take a few minutes)..."):
            transcription_file, detected_lang, transcribed_text = speech_to_text_with_lang(wav_file)
            if not transcription_file:
                return
            time.sleep(1)
        
        with st.spinner("🔧 Preprocessing text..."):
            processor = LecturePreprocessor()
            processed = processor.process_file(transcription_file)
            time.sleep(1)
        
        with st.spinner("⚙️ Generating embeddings..."):
            encoder = EncoderLayer()
            embeddings = encoder.process(processed["sentences"])
            time.sleep(1)
        
        with st.spinner("🔍 Extracting features..."):
            extractor = FeatureExtractor()
            features = extractor.process(processed["sentences"], embeddings)
            time.sleep(1)
        
        with st.spinner("📝 Generating summaries..."):
            summarizer = Summarizer()
            summaries = summarizer.process(processed["clean_text"], features["important_sentences"])
            time.sleep(1)
        
        st.session_state.pipeline_state["transcription_file"] = transcription_file
        st.session_state.pipeline_state["clean_text"] = processed["clean_text"]
        st.session_state.pipeline_state["sentences"] = processed["sentences"]
        st.session_state.pipeline_state["embeddings"] = embeddings
        st.session_state.pipeline_state["features"] = features
        st.session_state.pipeline_state["summaries"] = summaries
        st.session_state.pipeline_state["current_step"] = "summaries"
        
        render_success_message("✅ Processing complete! Move to the next step.")
        st.balloons()
        
    except Exception as e:
        render_error_message(f"Pipeline error: {str(e)}")

# ==============================
# 📊 SUMMARIES WITH LANGUAGE SELECTION
# ==============================
def page_summaries():
    if not st.session_state.pipeline_state["summaries"]:
        render_error_message("Please process a video first!")
        return
    
    st.markdown('<h2 class="section-title">🌍 Display Summaries In:</h2>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 3])
    with col1:
        summary_lang = st.radio(
            "Select Language:",
            options=["English", "Target Language"],
            help="English: Original English\nTarget Language: Your selected language"
        )
    
    with col2:
        if summary_lang == "Target Language":
            st.info(f"📝 Language: **{LANG_MAP.get(st.session_state.pipeline_state['language'], 'English')}**")
        else:
            st.info("📝 Language: **English**")
    
    st.divider()
    
    summaries = st.session_state.pipeline_state["summaries"]
    
    # Get summaries in selected language
    if summary_lang == "Target Language" and st.session_state.pipeline_state["language"] != "en":
        with st.spinner("🔄 Translating summaries to " + LANG_MAP.get(st.session_state.pipeline_state["language"]) + "..."):
            ai = GroqAI(st.session_state.pipeline_state["language"])
            ai.prepare_context(st.session_state.pipeline_state["clean_text"])
            
            extractive_text = ai.groq_generate(
                f"Translate to {LANG_MAP.get(st.session_state.pipeline_state['language'])} (keep formatting):\n\n{summaries['extractive_summary']}"
            )
            abstractive_text = ai.groq_generate(
                f"Translate to {LANG_MAP.get(st.session_state.pipeline_state['language'])} (keep formatting):\n\n{summaries['abstractive_summary']}"
            )
            keywords_text = ai.groq_generate(
                f"Translate these keywords to {LANG_MAP.get(st.session_state.pipeline_state['language'])}: {', '.join(st.session_state.pipeline_state['features']['keywords'])}"
            )
    else:
        extractive_text = summaries["extractive_summary"]
        abstractive_text = summaries["abstractive_summary"]
        keywords_text = ", ".join(st.session_state.pipeline_state["features"]["keywords"])
    
    st.markdown('<h2 class="section-title">📌 Extractive Summary</h2>', unsafe_allow_html=True)
    st.markdown(f'<div class="summary-box">{extractive_text}</div>', unsafe_allow_html=True)
    
    st.markdown('<h2 class="section-title">✨ Abstractive Summary</h2>', unsafe_allow_html=True)
    st.markdown(f'<div class="summary-box">{abstractive_text}</div>', unsafe_allow_html=True)
    
    st.markdown('<h2 class="section-title">🏷️ Key Topics</h2>', unsafe_allow_html=True)
    st.markdown(f'<div class="info-box">{keywords_text}</div>', unsafe_allow_html=True)

# ==============================
# 📚 LEARNING MATERIALS
# ==============================
def page_learning_materials():
    if not st.session_state.pipeline_state["clean_text"]:
        render_error_message("Please process a video first!")
        return
    
    lang = st.session_state.pipeline_state["language"]
    ai = GroqAI(lang)
    ai.prepare_context(st.session_state.pipeline_state["clean_text"])
    
    st.markdown('<h2 class="section-title">📚 Generate Learning Materials</h2>', unsafe_allow_html=True)
    
    material_type = st.selectbox(
        "Select Material Type:",
        ["📝 Notes", "❓ Q&A Pairs", "🔄 Revision Points", "📖 Definitions", "💡 Examples"]
    )
    
    if st.button("🎯 Generate", use_container_width=True, type="primary"):
        with st.spinner("✨ Generating..."):
            if material_type == "📝 Notes":
                content = ai.generate_notes()
            elif material_type == "❓ Q&A Pairs":
                content = ai.generate_qa()
            elif material_type == "🔄 Revision Points":
                content = ai.generate_revision()
            elif material_type == "📖 Definitions":
                content = ai.generate_definitions()
            else:
                content = ai.generate_examples()
            
            st.markdown(f'<div class="summary-box">{content}</div>', unsafe_allow_html=True)
            
            st.download_button(
                "⬇️ Download as Text",
                data=content,
                file_name=f"{material_type.split()[1].lower()}.txt",
                mime="text/plain"
            )

# ==============================
# 💬 CHATBOT
# ==============================
def page_chatbot():
    if not st.session_state.pipeline_state["clean_text"]:
        render_error_message("Please process a video first!")
        return
    
    lang = st.session_state.pipeline_state["language"]
    ai = GroqAI(lang)
    ai.prepare_context(st.session_state.pipeline_state["clean_text"])
    
    st.markdown('<h2 class="section-title">💬 Ask Questions & Clarify Doubts</h2>', unsafe_allow_html=True)
    
    chat_container = st.container()
    with chat_container:
        for msg in st.session_state.pipeline_state["chat_history"]:
            if msg["role"] == "user":
                st.markdown(f'<div class="chat-bubble-user">👤 {msg["content"]}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="chat-bubble-ai">🤖 {msg["content"]}</div>', unsafe_allow_html=True)
    
    st.divider()
    
    col1, col2 = st.columns([5, 1])
    with col1:
        user_question = st.text_input(
            "Your Question:",
            placeholder=LANG_PROMPTS.get(lang, "Ask your question:"),
            key=f"chat_input_{len(st.session_state.pipeline_state['chat_history'])}"
        )
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        ask_button = st.button("Send 📤", use_container_width=True, type="primary")
    
    if ask_button and user_question:
        st.session_state.pipeline_state["chat_history"].append({
            "role": "user",
            "content": user_question
        })
        
        with st.spinner("🤔 Thinking..."):
            response = ai.chat_answer(user_question)
        
        st.session_state.pipeline_state["chat_history"].append({
            "role": "assistant",
            "content": response
        })
        st.rerun()
    
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.pipeline_state["chat_history"] = []
        st.rerun()

# ==============================
# 🎯 QUIZ
# ==============================
def page_quiz():
    if not st.session_state.pipeline_state["clean_text"]:
        render_error_message("Please process a video first!")
        return
    
    lang = st.session_state.pipeline_state["language"]
    ai = GroqAI(lang)
    ai.prepare_context(st.session_state.pipeline_state["clean_text"])
    
    st.markdown('<h2 class="section-title">🎯 Take a Quiz</h2>', unsafe_allow_html=True)
    
    if not st.session_state.pipeline_state["quiz_data"]:
        if st.button("🚀 Generate Quiz", use_container_width=True, type="primary"):
            with st.spinner("📝 Generating quiz questions..."):
                quiz_text = ai.generate_quiz()
                quiz_data = ai.parse_mcqs(quiz_text)
                
                if quiz_data:
                    st.session_state.pipeline_state["quiz_data"] = quiz_data
                    st.session_state.pipeline_state["quiz_answers"] = {}
                    st.rerun()
                else:
                    render_error_message("Failed to parse quiz. Try again!")
    else:
        quiz_data = st.session_state.pipeline_state["quiz_data"]
        quiz_answers = st.session_state.pipeline_state["quiz_answers"]
        
        for i, q in enumerate(quiz_data):
            st.markdown(f'<div class="quiz-question"><strong>Q{i+1}. {q["question"]}</strong></div>', unsafe_allow_html=True)
            
            answer = st.radio(
                f"Select answer for Q{i+1}:",
                options=["A", "B", "C", "D"],
                format_func=lambda x: f"{x}) {q['options'][x]}",
                key=f"quiz_q{i}",
                index=0 if str(i) not in quiz_answers else ["A", "B", "C", "D"].index(quiz_answers[str(i)])
            )
            quiz_answers[str(i)] = answer
            st.divider()
        
        col1, col2, col3 = st.columns([1, 1, 1])
        with col1:
            if st.button("✓ Submit Quiz", use_container_width=True, type="primary"):
                score = 0
                for i, q in enumerate(quiz_data):
                    if quiz_answers.get(str(i)) == q["correct_answer"]:
                        score += 1
                
                st.success(f"🏆 Quiz Completed! Score: {score}/{len(quiz_data)}")
                
                with st.expander("📊 View Answers"):
                    for i, q in enumerate(quiz_data):
                        user_ans = quiz_answers.get(str(i), "—")
                        correct_ans = q["correct_answer"]
                        is_correct = user_ans == correct_ans
                        
                        status = "✅" if is_correct else "❌"
                        st.write(f"{status} Q{i+1}: {q['question']}")
                        st.write(f"   Your answer: {user_ans} - {q['options'][user_ans]}")
                        if not is_correct:
                            st.write(f"   Correct answer: {correct_ans} - {q['options'][correct_ans]}")
        
        with col2:
            if st.button("🔄 Reset Quiz", use_container_width=True):
                st.session_state.pipeline_state["quiz_data"] = None
                st.session_state.pipeline_state["quiz_answers"] = {}
                st.rerun()

# ==============================
# 🎯 MAIN APP
# ==============================
def main():
    render_header()
    
    with st.sidebar:
        st.markdown("### 📊 Pipeline Status")
        st.divider()
        
        if st.session_state.pipeline_state["clean_text"]:
            st.markdown("✅ **Processing Complete**")
            with st.expander("📈 Statistics"):
                stats = {
                    "Sentences": len(st.session_state.pipeline_state["sentences"]),
                    "Language": LANG_MAP.get(st.session_state.pipeline_state["language"], "English"),
                    "Text Length": f"{len(st.session_state.pipeline_state['clean_text'])} chars"
                }
                for key, value in stats.items():
                    st.write(f"- **{key}**: {value}")
        else:
            st.markdown("⏳ **Awaiting Input**")
    
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["📹 Upload & Process", "📊 Summaries", "📚 Materials", "💬 Chatbot", "🎯 Quiz"]
    )
    
    with tab1:
        page_input()
    with tab2:
        page_summaries()
    with tab3:
        page_learning_materials()
    with tab4:
        page_chatbot()
    with tab5:
        page_quiz()

if __name__ == "__main__":
    main()
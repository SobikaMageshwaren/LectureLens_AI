import whisper
from langdetect import detect
from typing import Tuple
import os

# -------------------------------
# 🔹 Main Function
# -------------------------------
def speech_to_text_with_lang(audio_path: str, model_size: str = "base", translate: bool = False) -> Tuple[str, str, str]:
    """
    Convert audio -> text, detect language, optionally translate to English
    """

    print("🔄 Loading Whisper model...")
    model_whisper = whisper.load_model(model_size)

    # Decide task: transcribe in original language or translate to English
    task = "translate" if translate else "transcribe"

    print(f"🎤 Processing audio with task='{task}' ...")
    result = model_whisper.transcribe(audio_path, task=task)
    text = result["text"].strip()

    # If translate=False, detect original language
    if not translate:
        detected_lang = detect(text)
        english_text = None
        original_text = text
    else:
        detected_lang = detect(text)  # detect language of original audio
        original_text = None  # Whisper translate returns English directly
        english_text = text

    # -------------------
    # Save to file
    # -------------------
    output_file = os.path.splitext(audio_path)[0] + "_transcription.txt"
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(f"Detected Language: {detected_lang}\n\n")
        if original_text:
            f.write("Original Transcript:\n")
            f.write(original_text + "\n\n")
        if english_text:
            f.write("English Translation:\n")
            f.write(english_text + "\n")

    print(f"💾 Results saved to {output_file}")
    return detected_lang, original_text, english_text

# -------------------------------
# 🔥 TEST RUN
# -------------------------------
if __name__ == "__main__":
    print("hi, working")
    audio_file = "D:/8 SEM LAB/NLP LAB/audio.wav"
    lang, orig_text, en_text = speech_to_text_with_lang(audio_file, model_size="base", translate=True)

    if orig_text:
        print("\n📝 Original Transcript:")
        print(orig_text)

    print("\n🌍 Detected Language:", lang)

    if en_text:
        print("\n📝 English Translation:")
        print(en_text)
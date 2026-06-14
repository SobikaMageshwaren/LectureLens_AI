# ==========================
# Multilingual Layer - Translation Module
# ==========================
from transformers import MBartForConditionalGeneration, MBart50TokenizerFast
import torch

class MultilingualTranslator:
    def __init__(self, model_name="facebook/mbart-large-50-many-to-many-mmt"):
        """
        Initialize the mBART model and tokenizer.
        """
        self.tokenizer = MBart50TokenizerFast.from_pretrained(model_name)
        self.model = MBartForConditionalGeneration.from_pretrained(model_name)
        print(f"✅ Loaded multilingual model: {model_name}")

    def translate(self, text, target_lang="hi"):
        """
        Translate English text into the target language.
        target_lang options: 'hi' (Hindi), 'ta' (Tamil), etc.
        """
        # Set target language code
        lang_code_map = {
            "hi": "hi_IN",
            "ta": "ta_IN",
            "en": "en_XX"
        }

        if target_lang not in lang_code_map:
            raise ValueError(f"Unsupported language: {target_lang}")

        self.tokenizer.src_lang = "en_XX"  # English source
        encoded = self.tokenizer(text, return_tensors="pt", padding=True)
        generated_tokens = self.model.generate(
            **encoded, forced_bos_token_id=self.tokenizer.lang_code_to_id[lang_code_map[target_lang]]
        )
        translated_text = self.tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]
        return translated_text


# ==========================
# 🔥 RUN SCRIPT EXAMPLE
# ==========================
if __name__ == "__main__":
    translator = MultilingualTranslator()

    english_text = """
    Natural Language Processing (NLP) is a field of AI that focuses on the interaction between humans and computers using natural language.
    """

    hindi_translation = translator.translate(english_text, target_lang="hi")
    tamil_translation = translator.translate(english_text, target_lang="ta")

    print("\n📌 Original (English):\n", english_text)
    print("\n📌 Hindi Translation:\n", hindi_translation)
    print("\n📌 Tamil Translation:\n", tamil_translation)
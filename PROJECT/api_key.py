from groq import Groq

# 💡 Replace with your real API key
GROQ_API_KEY = ""

client = Groq(api_key=GROQ_API_KEY)

messages = [
    {"role": "user", "content": "Explain NLP in simple terms for beginners."}
]

try:
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",  # ← supported replacement model
        messages=messages
    )

    print("\n💬 Groq AI Response:\n")
    print(response.choices[0].message.content)

except Exception as e:
    print("❌ API Test Failed:", e)
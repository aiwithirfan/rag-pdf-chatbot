from groq import Groq
import os
from dotenv import load_dotenv

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def generate_answer(query, contexts):
    context_text = "\n".join([c['metadata']['text'] for c in contexts])

    prompt = f"""
Answer ONLY from the context below.
If answer not found, say: "The answer is not available in the provided document."

Context:
{context_text}

Question:
{query}
"""

    response = client.chat.completions.create(
        model="llama3-8b-8192",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt}
        ]
    )

    return response.choices[0].message.content

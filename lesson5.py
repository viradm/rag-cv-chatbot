from dotenv import load_dotenv
import os
load_dotenv()
from groq import Groq

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

retrieved_context = """

RAG stands for Retrieval Augmented Generation. It combines a retrieval 

system with a language model. The retrieval system finds relevant 

documents and the language model generates an answer based on them.

"""

question = "What is RAG and how does it work?"

prompt = f"""Answer the question using only the context below.

If the answer is not in the context, say I don't know.

Context:

{retrieved_context}

Question: {question}

"""

response = client.chat.completions.create(

    model="llama-3.3-70b-versatile",

    messages=[

        {"role": "user", "content": prompt}

    ]

)

print("Question:", question)

print()

print("Answer:")

print(response.choices[0].message.content)


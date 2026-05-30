from dotenv import load_dotenv
import os
load_dotenv()
import chromadb

from sentence_transformers import SentenceTransformer

from groq import Groq

from pypdf import PdfReader

def read_pdf(path):

    reader = PdfReader(path)

    text = ""

    for page in reader.pages:

        text += page.extract_text()

    return text

def chunk_document(text, chunk_size=40):

    words = text.split()

    chunks = []

    for i in range(0, len(words), chunk_size):

        chunk = " ".join(words[i:i+chunk_size])

        chunks.append(chunk)

    return chunks

def build_index(chunks, collection):

    model = SentenceTransformer('all-MiniLM-L6-v2')

    embeddings = model.encode(chunks).tolist()

    collection.add(

        documents=chunks,

        embeddings=embeddings,

        ids=[f"chunk_{i}" for i in range(len(chunks))]

    )

    return model

def retrieve(question, model, collection, n=2):

    query_embedding = model.encode([question]).tolist()

    results = collection.query(

        query_embeddings=query_embedding,

        n_results=n

    )

    return results['documents'][0]

def generate(question, context_chunks, groq_client):

    context = "\n\n".join(context_chunks)

    prompt = f"""You are a helpful assistant that answers questions about Virad Mathur's CV.

Answer the question using only the context below.

If the answer is not in the context, say I don't know.

Context:

{context}

Question: {question}

"""

    response = groq_client.chat.completions.create(

        model="llama-3.3-70b-versatile",

        messages=[{"role": "user", "content": prompt}]

    )

    return response.choices[0].message.content

print("Reading your CV...")

cv_text = read_pdf(r"C:\Users\ZEPHYRUS\OneDrive\Desktop\Virad Mathur_Applied_AI_CV.pdf")

print(f"CV loaded - {len(cv_text.split())} words found")

print()

print("Building index...")

client_db = chromadb.PersistentClient(path="./cv_db")

collection = client_db.get_or_create_collection(name="cv_store")

groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

chunks = chunk_document(cv_text)

embed_model = build_index(chunks, collection)

print(f"Indexed {len(chunks)} chunks from your CV")

print()

print("CV Chatbot ready! Ask me anything about Virad's CV.")

print("Type 'quit' to exit")

print("-" * 40)

while True:

    question = input("You: ")

    if question.lower() == "quit":

        break

    

    context_chunks = retrieve(question, embed_model, collection)

    answer = generate(question, context_chunks, groq_client)

    

    print(f"Bot: {answer}")

    print()


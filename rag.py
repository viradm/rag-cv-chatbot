from dotenv import load_dotenv
import os
load_dotenv()
import chromadb

from sentence_transformers import SentenceTransformer

from groq import Groq

# Your document - replace this with anything you want

document = """

Machine learning is a subset of artificial intelligence that enables 

systems to learn from data without being explicitly programmed.

There are three main types of machine learning. Supervised learning uses 

labelled data to train models. Unsupervised learning finds patterns in 

unlabelled data. Reinforcement learning trains agents through rewards 

and penalties.

Python is the most popular language for machine learning. Key libraries 

include Scikit-learn for classical ML, TensorFlow and PyTorch for deep 

learning, and Pandas for data manipulation.

Neural networks are inspired by the human brain. They consist of layers 

of nodes that process information. Deep learning uses neural networks 

with many layers to solve complex problems like image recognition and 

natural language processing.

RAG stands for Retrieval Augmented Generation. It combines a retrieval 

system with a language model. The retrieval system finds relevant 

documents and the language model generates an answer based on them.

"""

# Step 1 - chunk the document

def chunk_document(text, chunk_size=40):

    words = text.split()

    chunks = []

    for i in range(0, len(words), chunk_size):

        chunk = " ".join(words[i:i+chunk_size])

        chunks.append(chunk)

    return chunks

# Step 2 - embed and store

def build_index(chunks, collection):

    model = SentenceTransformer('all-MiniLM-L6-v2')

    embeddings = model.encode(chunks).tolist()

    collection.add(

        documents=chunks,

        embeddings=embeddings,

        ids=[f"chunk_{i}" for i in range(len(chunks))]

    )

    return model

# Step 3 - retrieve relevant chunks

def retrieve(question, model, collection, n=2):

    query_embedding = model.encode([question]).tolist()

    results = collection.query(

        query_embeddings=query_embedding,

        n_results=n

    )

    return results['documents'][0]

# Step 4 - generate answer

def generate(question, context_chunks, groq_client):

    context = "\n\n".join(context_chunks)

    prompt = f"""Answer the question using only the context below.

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

# Setup

print("Setting up RAG system...")

client_db = chromadb.PersistentClient(path="./rag_db")

collection = client_db.get_or_create_collection(name="rag")

groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

chunks = chunk_document(document)

embed_model = build_index(chunks, collection)

print(f"Indexed {len(chunks)} chunks")

print()

# Chat loop

print("RAG Chatbot ready! Type 'quit' to exit")

print("-" * 40)

while True:

    question = input("You: ")

    if question.lower() == "quit":

        break

    

    context_chunks = retrieve(question, embed_model, collection)

    answer = generate(question, context_chunks, groq_client)

    

    print(f"Bot: {answer}")

    print()


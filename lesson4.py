import chromadb
from sentence_transformers import SentenceTransformer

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

def chunk_document(text, chunk_size=40):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i+chunk_size])
        chunks.append(chunk)
    return chunks

chunks = chunk_document(document)
print(f"Document split into {len(chunks)} chunks")
print()
for i, chunk in enumerate(chunks):
    print(f"Chunk {i+1}: {chunk}")
print()

model = SentenceTransformer('all-MiniLM-L6-v2')
client = chromadb.PersistentClient(path="./db2")
collection = client.get_or_create_collection(name="lesson4")

embeddings = model.encode(chunks).tolist()
collection.add(
    documents=chunks,
    embeddings=embeddings,
    ids=[f"chunk_{i}" for i in range(len(chunks))]
)

def retrieve(question, n=1):
    query_embedding = model.encode([question]).tolist()
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=n
    )
    return results['documents'][0]

questions = [
    "What is supervised learning?",
    "What Python libraries are used in ML?",
    "What is RAG?",
]

for question in questions:
    print(f"Question: {question}")
    chunks_found = retrieve(question)
    print(f"Most relevant chunk:")
    print(f"  -> {chunks_found[0]}")
    print()

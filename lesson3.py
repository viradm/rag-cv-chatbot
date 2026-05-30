import chromadb
from sentence_transformers import SentenceTransformer

# Create a local ChromaDB database
# This saves to a folder called 'db' on your computer
client = chromadb.PersistentClient(path="./db")

# Create a collection (like a table in a normal database)
collection = client.get_or_create_collection(name="my_docs")

# Our documents
documents = [
    "The dog ran across the park",
    "A puppy was playing in the garden",
    "The car drove down the motorway",
    "Machine learning is a type of AI",
    "Python is a popular programming language",
    "Neural networks are used in deep learning",
]

# Embed them
model = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = model.encode(documents).tolist()

# Store in ChromaDB
collection.add(
    documents=documents,
    embeddings=embeddings,
    ids=[f"doc_{i}" for i in range(len(documents))]
)

print(f"Stored {collection.count()} documents in the database")
print()

# Now search it
query = "I have a pet animal at home"
query_embedding = model.encode([query]).tolist()

results = collection.query(
    query_embeddings=query_embedding,
    n_results=2
)

print(f"Query: {query}")
print()
print("Top 2 most relevant documents:")
for doc in results['documents'][0]:
    print(f"  → {doc}")

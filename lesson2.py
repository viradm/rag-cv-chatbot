import sys
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer('all-MiniLM-L6-v2')

sentences = [
    "The dog ran across the park",
    "A puppy was playing in the garden",
    "The car drove down the motorway",
    "Machine learning is a type of AI",
]

embeddings = model.encode(sentences)

print("Number of sentences:", len(sentences))
print("Each embedding has this many numbers:", len(embeddings[0]))
print()

for i, sentence in enumerate(sentences):
    print(f"Sentence: {sentence}")
    print(f"First 5 numbers: {embeddings[i][:5]}")
    print()

scores = cosine_similarity([embeddings[0]], embeddings)[0]

print("Similarity to 'The dog ran across the park':")
for i, sentence in enumerate(sentences):
    print(f"  {scores[i]:.2f} -- {sentence}")

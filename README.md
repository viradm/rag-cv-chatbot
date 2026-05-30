# RAG CV Chatbot

A conversational AI chatbot that answers questions about any document using Retrieval Augmented Generation (RAG).

Built as a learning project to understand how RAG systems work from scratch.

## What it does

- Reads a PDF document and splits it into chunks
- Converts each chunk into vector embeddings using Sentence Transformers
- Stores embeddings in ChromaDB for fast semantic search
- When you ask a question, finds the most relevant chunks
- Passes those chunks to Llama 3 (via Groq) to generate a grounded answer
- Never hallucinates — only answers from the document

## Tech stack

- Python
- ChromaDB — vector database
- Sentence Transformers — text embeddings
- Groq API — LLM inference (Llama 3.3 70B)
- pypdf — PDF reading

## How to run

1. Clone the repo
   git clone https://github.com/viradm/rag-cv-chatbot.git
   cd rag-cv-chatbot

2. Create a virtual environment
   python -m venv venv
   venv\Scripts\activate

3. Install dependencies
   pip install chromadb sentence-transformers groq pypdf python-dotenv scikit-learn

4. Add your Groq API key
   Create a .env file and add:
   GROQ_API_KEY=your-key-here

5. Run the chatbot
   python cv_rag.py

## Example questions

- What companies has Virad worked for?
- What is Virad's dissertation about?
- What machine learning skills does Virad have?
- Is Virad eligible to work in the UK?
- Does Virad have a PhD? (returns I don't know - no hallucination)

## What I learned

- How embeddings convert text into vectors that capture semantic meaning
- How vector databases enable similarity search across thousands of documents
- How RAG prevents LLM hallucination by grounding answers in retrieved context
- How to chunk documents optimally for retrieval quality
- How to connect retrieval systems to LLM APIs

## Author

Virad Mathur
MSc Data Science, Nottingham Trent University
linkedin.com/in/virad-mathur

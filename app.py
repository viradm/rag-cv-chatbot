import streamlit as st
import chromadb
from sentence_transformers import SentenceTransformer
from groq import Groq
from pypdf import PdfReader
from dotenv import load_dotenv
import os

load_dotenv()

st.set_page_config(page_title="RAG CV Chatbot", page_icon="🤖")
st.title("🤖 RAG CV Chatbot")
st.markdown("Ask me anything about Virad's CV")

@st.cache_resource
def setup():
    reader = PdfReader(r"C:\Users\ZEPHYRUS\OneDrive\Desktop\Virad Mathur_Applied_AI_CV.pdf")
    text = ""
    for page in reader.pages:
        text += page.extract_text()

    words = text.split()
    chunks = []
    for i in range(0, len(words), 60):
        chunks.append(" ".join(words[i:i+60]))

    model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = model.encode(chunks).tolist()

    client_db = chromadb.PersistentClient(path="./cv_db_streamlit")
    collection = client_db.get_or_create_collection(name="cv_store")
    
    if collection.count() == 0:
        collection.add(
            documents=chunks,
            embeddings=embeddings,
            ids=[f"chunk_{i}" for i in range(len(chunks))]
        )

    groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
    return model, collection, groq_client

model, collection, groq_client = setup()

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask something about Virad's CV..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    query_embedding = model.encode([prompt]).tolist()
    results = collection.query(query_embeddings=query_embedding, n_results=2)
    context = "\n\n".join(results['documents'][0])

    full_prompt = f"""You are a helpful assistant answering questions about Virad Mathur's CV.
Answer using only the context below. If the answer is not in the context, say I don't know.

Context:
{context}

Question: {prompt}
"""

    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": full_prompt}]
    )

    answer = response.choices[0].message.content
    st.session_state.messages.append({"role": "assistant", "content": answer})
    with st.chat_message("assistant"):
        st.markdown(answer)

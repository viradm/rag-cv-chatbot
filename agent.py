import os
import requests
import streamlit as st
import chromadb
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from bs4 import BeautifulSoup
from dotenv import load_dotenv

load_dotenv()

def search_web(query):
    try:
        from googlesearch import search
        results = list(search(query, num_results=3, advanced=True))
        if not results:
            return "No results found."
        output = ""
        for r in results:
            output += f"Title: {r.title}\n"
            output += f"Summary: {r.description}\n"
            output += f"URL: {r.url}\n\n"
        return output
    except Exception as e:
        return f"Search failed: {str(e)}"

def read_url(url):
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        response = requests.get(url, headers=headers, timeout=10)
        soup = BeautifulSoup(response.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()
        text = soup.get_text(separator=" ", strip=True)
        return text[:3000]
    except Exception as e:
        return f"Could not read URL: {str(e)}"

def calculate(expression):
    try:
        result = eval(expression)
        return f"Result: {result}"
    except Exception as e:
        return f"Calculation failed: {str(e)}"

def search_cv(query, model, collection):
    try:
        query_embedding = model.encode([query]).tolist()
        results = collection.query(
            query_embeddings=query_embedding,
            n_results=2
        )
        return "\n\n".join(results['documents'][0])
    except Exception as e:
        return f"CV search failed: {str(e)}"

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

    embed_model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = embed_model.encode(chunks).tolist()

    client_db = chromadb.PersistentClient(path="./agent_db")
    collection = client_db.get_or_create_collection(name="agent_cv")

    if collection.count() == 0:
        collection.add(
            documents=chunks,
            embeddings=embeddings,
            ids=[f"chunk_{i}" for i in range(len(chunks))]
        )

    groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
    return embed_model, collection, groq_client

def run_agent(user_question, embed_model, collection, groq_client):
    tool_prompt = f"""You are an AI agent with access to these tools:

1. search_web - search the internet for current information
2. read_url - read and summarise a webpage from a URL
3. calculate - perform a mathematical calculation
4. search_cv - search Virad Mathur's CV for information about his experience and skills

Based on the user question below, decide which tool to use.
Reply with ONLY the tool name and the input, in this exact format:
TOOL: tool_name
INPUT: the input to pass to the tool

User question: {user_question}
"""

    tool_decision = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": tool_prompt}]
    )

    decision_text = tool_decision.choices[0].message.content
    lines = decision_text.strip().split("\n")

    tool_name = ""
    tool_input = ""
    for line in lines:
        if line.startswith("TOOL:"):
            tool_name = line.replace("TOOL:", "").strip()
        if line.startswith("INPUT:"):
            tool_input = line.replace("INPUT:", "").strip()

    st.info(f"Using tool: **{tool_name}** with input: *{tool_input}*")

    if "search_web" in tool_name:
        tool_result = search_web(tool_input)
    elif "read_url" in tool_name:
        tool_result = read_url(tool_input)
    elif "calculate" in tool_name:
        tool_result = calculate(tool_input)
    elif "search_cv" in tool_name:
        tool_result = search_cv(tool_input, embed_model, collection)
    else:
        tool_result = search_cv(user_question, embed_model, collection)

    final_prompt = f"""You are a helpful AI assistant.
Using the information below, answer the user question clearly and concisely.

Tool used: {tool_name}
Information retrieved:
{tool_result}

User question: {user_question}

Answer:"""

    final_response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": final_prompt}]
    )

    return final_response.choices[0].message.content, tool_name, tool_result

st.set_page_config(page_title="AI Agent", page_icon="🤖")
st.title("🤖 Autonomous AI Agent")
st.markdown("I can search the web, read URLs, do calculations, and search Virad's CV")

with st.expander("What can I do?"):
    st.markdown("""
- 🔍 **Search the web** — ask about current news or topics
- 🌐 **Read a URL** — paste a link and I will summarise it
- 🧮 **Calculate** — any maths expression
- 📄 **Search CV** — ask about Virad's experience and skills
""")

embed_model, collection, groq_client = setup()

if "agent_messages" not in st.session_state:
    st.session_state.agent_messages = []

for message in st.session_state.agent_messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask me anything..."):
    st.session_state.agent_messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer, tool_used, tool_result = run_agent(
                prompt, embed_model, collection, groq_client
            )
        st.markdown(answer)
        with st.expander("See what the agent did"):
            st.write(f"Tool used: {tool_used}")
            st.write(f"Raw tool output: {tool_result[:500]}...")

    st.session_state.agent_messages.append({"role": "assistant", "content": answer})

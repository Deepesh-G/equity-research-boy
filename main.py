# main.py — Gemini 2.5 Flash RAG with voice & graph
import os
import re
import requests
import base64
import io
import streamlit as st
import streamlit.components.v1 as components
from gtts import gTTS
from dotenv import load_dotenv
from bs4 import BeautifulSoup
import matplotlib.pyplot as plt

from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings
)
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough

# Load env

load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    st.error(" Missing GOOGLE_API_KEY! Add it to your .env file.")
    st.stop()


# text pre-processing tech
def clean_text(text):
    text = re.sub(r"<script.*?>.*?</script>", "", text, flags=re.DOTALL)
    text = re.sub(r"{.*?}", "", text, flags=re.DOTALL)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def sanitize_answer(text, llm):
    text_strip = text.strip()
    if text_strip.startswith("{") or "[" in text_strip:
        cleaned = llm.invoke(
            f"Rewrite the following into clean natural human language. "
            f"NEVER return JSON, code, or brackets:\n\n{text}"
        )
        return getattr(cleaned, "content", str(cleaned))
    return text

def load_url_with_headers(url):
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }
    try:
        resp = requests.get(url, headers=headers, timeout=12)
        resp.raise_for_status()
    except Exception as e:
        return None, f"Failed to load URL: {e}"
    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    return soup.get_text(separator=" ", strip=True), None

def tts_base64(answer_text, lang="en"):
    mp3_fp = io.BytesIO()
    tts = gTTS(text=answer_text, lang=lang)
    tts.write_to_fp(mp3_fp)
    mp3_fp.seek(0)
    return base64.b64encode(mp3_fp.read()).decode("utf-8")


# UI Setup
st.set_page_config(page_title="NewsBot — Gemini 2.5 Flash RAG", layout="wide")
st.title("📰 NewsBot — Gemini 2.5 Flash")
st.sidebar.title("Add News Article URLs (1-5)")

urls = [st.sidebar.text_input(f"URL {i+1}") for i in range(5)]
process_button = st.sidebar.button("Process URLs")
show_graph_button = st.sidebar.button("Show Graph")

FAISS_DIR = "faiss_index_gemini"
EMBED_MODEL = "text-embedding-004"
MODEL_NAME = "gemini-2.5-flash"

# LLM
llm = ChatGoogleGenerativeAI(
    model=MODEL_NAME,
    google_api_key=GOOGLE_API_KEY,
    temperature=0.0,
    max_output_tokens=800
)

# Process URLs

if process_button:
    valid_urls = [u for u in urls if u.strip()]
    if not valid_urls:
        st.error(" Please enter at least 1 valid URL.")
        st.stop()
    st.info(" Fetching & processing URLs...")

    docs = []
    for url in valid_urls:
        st.write(f"⬇ Loading: {url}")
        text, err = load_url_with_headers(url)
        if err:
            st.error(f" {err}")
            continue
        cleaned = clean_text(text)
        docs.append({
            "page_content": cleaned,
            "metadata": {"source": url}
        })

    if not docs:
        st.error("No usable content found.")
        st.stop()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=150)
    final_docs = splitter.create_documents(
        [d["page_content"] for d in docs],
        metadatas=[d["metadata"] for d in docs]
    )

    embeddings = GoogleGenerativeAIEmbeddings(model=EMBED_MODEL, google_api_key=GOOGLE_API_KEY)
    vectorstore = FAISS.from_documents(final_docs, embeddings)
    vectorstore.save_local(FAISS_DIR)
    st.success("🎉 FAISS vectorstore created & saved locally.")
    st.balloons()


# Query / RAG

st.markdown("---")
st.subheader("Ask a question about ingested articles")
query = st.text_input("Enter your question:")

retriever = None
if os.path.exists(FAISS_DIR):
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBED_MODEL, google_api_key=GOOGLE_API_KEY)
    vectorstore = FAISS.load_local(FAISS_DIR, embeddings, allow_dangerous_deserialization=True)
    retriever = vectorstore.as_retriever()

if query and retriever:
    prompt = ChatPromptTemplate.from_template("""
You are a professional news analysis assistant.  
Follow these rules strictly:

- ALWAYS answer in clean, natural language paragraphs.  
- NEVER output JSON, lists, brackets, or code blocks.  
- Rewrite any messy text into professional English.  
- Provide short point-wise summary at the end.
- If user ask for point-wise or bullet format provide it, but keep it natural.
- If unsure, say "I don't know".
- Clean and rewrite messy context.
- Mainly try to answer from the provided context.
- If the context does not contain the answer, you can use information out sources to answer the question..


Context:
{context}

Question:
{question}

Final Answer:
""")

    rag_chain = (RunnableParallel(context=retriever, question=RunnablePassthrough()) | prompt | llm)
    with st.spinner("Generating answer..."):
        result = rag_chain.invoke(query)

    answer_raw = getattr(result, "content", None) or getattr(result, "output", None) or str(result)
    answer = sanitize_answer(answer_raw, llm)
    st.markdown("### ✅ Answer")
    st.write(answer)

    #  Voice Button 
    try:
        b64_mp3 = tts_base64(answer)
        audio_html = f"""
        <audio id="nb_voice_reader" src="data:audio/mp3;base64,{b64_mp3}"></audio>
        <button id="floating_audio_btn"
            onclick="
                const audio = document.getElementById('nb_voice_reader');
                const btn = document.getElementById('floating_audio_btn');
                if (audio.paused) {{
                    audio.play();
                    btn.innerHTML = '⏸';
                }} else {{
                    audio.pause();
                    btn.innerHTML = '▶';
                }}
            "
            style="
                position: fixed;
                bottom: 26px;
                right: 26px;
                width: 60px;
                height: 60px;
                border-radius: 50%;
                background: #10b981;
                color: white;
                font-size: 28px;
                border: none;
                cursor: pointer;
                box-shadow: 0 0 15px rgba(16,185,129,0.7);
            ">
            ▶
        </button>
        """
        components.html(audio_html, height=100)
    except Exception as e:
        st.warning("Voice generation failed: " + str(e))

    # Retrieved Sources 
    try:
        retrieved_docs = retriever._get_relevant_documents(query=query, run_manager=None)
    except Exception as e:
        st.warning("Error retrieving documents: " + str(e))
        retrieved_docs = []

    st.subheader("🔗 Sources Used")
    sources = []
    for doc in retrieved_docs:
        source = (doc.metadata or {}).get("source")
        if source and source not in sources:
            sources.append(source)

    if not sources:
        st.write("No sources retrieved.")
    else:
        for source in sources:
            st.write(f"- {source}")


# Show Graph Button

if show_graph_button and retriever:
    try:
        retrieved_docs = retriever._get_relevant_documents(query=query or "", run_manager=None)
        doc_lengths = [len(d.page_content) for d in retrieved_docs]

        if doc_lengths:
            fig, ax = plt.subplots()
            ax.bar(range(len(doc_lengths)), doc_lengths, color="#10b981")
            ax.set_xlabel("Document Index")
            ax.set_ylabel("Length (chars)")
            ax.set_title("Length of Retrieved Documents")
            st.pyplot(fig)
        else:
            st.write("No documents to show in graph.")
    except Exception as e:
        st.warning("Error generating graph: " + str(e))

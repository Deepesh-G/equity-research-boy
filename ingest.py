# ingest.py content placeholder
"""
Simple CLI ingestion script that reads a newline-separated file of URLs
and builds the FAISS index (same models/config as main.py).
"""

import os
from dotenv import load_dotenv
load_dotenv()

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import UnstructuredURLLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

FAISS_DIR = "faiss_index_gemini"
EMBEDDING_MODEL = "text-embedding-004"
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

def ingest_urls(urls):
    urls = [u.strip() for u in urls if u.strip()]
    if not urls:
        raise ValueError("No URLs provided.")
    loader = UnstructuredURLLoader(urls=urls)
    data = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ".", ","],
        chunk_size=1000
    )
    docs = splitter.split_documents(data)

    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=GOOGLE_API_KEY
    )

    vectorstore = FAISS.from_documents(docs, embeddings)
    vectorstore.save_local(FAISS_DIR)
    print(f"Saved FAISS index to {FAISS_DIR}")

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python ingest.py urls.txt")
        sys.exit(1)
    urls_file = sys.argv[1]
    with open(urls_file, "r", encoding="utf-8") as f:
        urls = f.read().splitlines()
    ingest_urls(urls)

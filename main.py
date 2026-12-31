import os
import pymupdf
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile
from langchain.chat_models import init_chat_model
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, Filter, VectorParams

load_dotenv()
app = FastAPI(title="Document AI")
embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
client = QdrantClient(path="qdrant_data", force_disable_check_same_thread=True)
llm = init_chat_model(os.environ["LLM_MODEL"])

def new_collection():
    if client.collection_exists("docs"):
        client.delete("docs", points_selector=Filter()); return
    client.create_collection(
        "docs", vectors_config=VectorParams(size=384, distance=Distance.COSINE))

def get_store():
    return QdrantVectorStore(client=client, collection_name="docs", embedding=embeddings)

@app.post("/upload")
def upload(file: UploadFile):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Please upload a PDF")
    doc = pymupdf.open(stream=file.file.read(), filetype="pdf")
    texts = [page.get_text() for page in doc]
    pages = [{"page": n} for n in range(1, len(texts) + 1)]
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.create_documents(texts, metadatas=pages)
    if not chunks:
        raise HTTPException(400, "No text found. This PDF may be scanned.")
    new_collection()
    get_store().add_documents(chunks)
    return {"file": file.filename, "pages": len(texts), "cards": len(chunks)}

@app.get("/ask")
def ask(question: str):
    if not client.collection_exists("docs"):
        raise HTTPException(400, "Upload a PDF first")
    hits = get_store().similarity_search(question, k=10)
    context = "\n\n".join(
        f"[page {h.metadata['page']}]\n{h.page_content}" for h in hits)
    answer = llm.invoke(
        "Answer only from the context, in simple words, and give page numbers. "
        "If the answer is not there, say you don't know.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}")
    return {"answer": answer.text, "pages_searched": sorted({h.metadata["page"] for h in hits})}

import atexit; atexit.register(client.close)

from fastapi.responses import FileResponse

@app.get("/")
def home():
    return FileResponse("index.html")


@app.get("/summarize")
def summarize():
    if not client.collection_exists("docs"):
        raise HTTPException(400, "Upload a PDF first")
    points = client.scroll("docs", limit=10000)[0]
    if not points:
        raise HTTPException(400, "Upload a PDF first")
    points.sort(key=lambda p: p.payload["metadata"]["page"])
    text = "\n".join(
        f"[page {p.payload['metadata']['page']}] {p.payload['page_content']}"
        for p in points)
    answer = llm.invoke(
        "Summarize this document in simple words. Give a short overview, "
        "then the main points with page numbers.\n\n" + text[:200000])
    return {"summary": answer.text}

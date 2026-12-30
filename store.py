import pymupdf
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

doc = pymupdf.open("pythonBOOK.pdf")
texts = [page.get_text() for page in doc]
pages = [{"page": n} for n in range(1, len(texts) + 1)]

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
chunks = splitter.create_documents(texts, metadatas=pages)
print("Storing", len(chunks), "cards. Please wait...")

embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
store = QdrantVectorStore.from_documents(
    chunks, embeddings, path="qdrant_data",
    collection_name="docs", force_recreate=True)

question = "What is type conversion?"
for hit in store.similarity_search(question, k=3):
    print("\n--- page", hit.metadata["page"], "---")
    print(hit.page_content[:300])

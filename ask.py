import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore

load_dotenv()
embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
store = QdrantVectorStore.from_existing_collection(
    embedding=embeddings, path="qdrant_data", collection_name="docs")
llm = init_chat_model(os.environ["LLM_MODEL"])

while True:
    question = input("\nAsk (or type exit): ").strip()
    if question.lower() == "exit":
        break
    found = store.similarity_search(question, k=5)
    hits = list({h.page_content: h for h in found}.values())
    context = "\n\n".join(
        f"[page {h.metadata['page']}]\n{h.page_content}" for h in hits)
    answer = llm.invoke(
        "Answer only from the context, in simple words, and give page numbers. "
        "If the answer is not there, say you don't know.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}")
    print("\n" + answer.text)

store.client.close()

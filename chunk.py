import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter

doc = pymupdf.open("pythonBOOK.pdf")
texts = [page.get_text() for page in doc]
pages = [{"page": n} for n in range(1, len(texts) + 1)]

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
chunks = splitter.create_documents(texts, metadatas=pages)

print("Pages:", len(texts))
print("Cards:", len(chunks))
for chunk in chunks[20:23]:
    print("\n--- from page", chunk.metadata["page"], "---")
    print(chunk.page_content)

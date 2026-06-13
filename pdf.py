import ollama

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.vectorstores.utils import filter_complex_metadata


# Load PDF
FILE_PATH = r"C:\Users\BINDU SHREE\OneDrive\Desktop\cover(demo).pdf"

loader = PyPDFLoader(FILE_PATH)
docs = loader.load()

print("PDF loaded successfully!")
print("Pages:", len(docs))


# Split text
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=60
)

texts = text_splitter.split_documents(docs)
texts = filter_complex_metadata(texts)

print("Chunks created:", len(texts))


# Embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Embeddings loaded")


# Vector Store
v_store = Chroma(
    collection_name="sample_rag",
    embedding_function=embeddings
)

v_store.add_documents(texts)

print("Documents stored")
print("Count:", v_store._collection.count())


# Retriever
retriever = v_store.as_retriever()

model = "llama3:8b"


def ask_llm(prompt):
    response = ollama.chat(
        model=model,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        stream=True
    )

    for res in response:
        print(res["message"]["content"], end="", flush=True)


# Chat Loop
while True:

    query = input("\nAsk Question (type exit to quit): ")

    if query.lower() == "exit":
        break

    retrieved_docs = retriever.invoke(query)

    context = "\n\n".join(
        [doc.page_content for doc in retrieved_docs]
    )

    prompt = f"""
Answer the question using only the provided context.

Context:
{context}

Question:
{query}

Answer:
"""

    print("\nAnswer:\n")
    ask_llm(prompt)
    print()
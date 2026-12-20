import os

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# STEP 1: Load documents
DOCUMENT_FOLDER = "documents"
documents = []

for filename in os.listdir(DOCUMENT_FOLDER):
    if filename.endswith(".txt"):
        file_path = os.path.join(DOCUMENT_FOLDER, filename)
        loader = TextLoader(file_path, encoding="utf-8")
        documents.extend(loader.load())

print("Documents loaded:", len(documents))


# STEP 2: Split documents into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(documents)
# Add chunk sequence numbers
for i, chunk in enumerate(chunks):
    chunk.metadata["chunk_number"] = i

print("Chunks created:", len(chunks))


# STEP 3: Load the embedding model
print("\nLoading embedding model...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding model loaded!")


# STEP 4: Store embeddings in ChromaDB
print("\nCreating vector database...")

# Delete the previous vector database collection
Chroma(
    persist_directory="./vectorstore",
    embedding_function=embeddings,
    collection_name="it_support"
).delete_collection()

# Create a fresh vector database
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./vectorstore",
    collection_name="it_support"
)

print("Vector database created successfully!")
print("Total chunks stored:", vectorstore._collection.count())

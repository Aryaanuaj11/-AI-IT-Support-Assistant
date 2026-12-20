from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# STEP 1: Load the embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# STEP 2: Connect to the vector database
vectorstore = Chroma(
    persist_directory="./vectorstore",
    embedding_function=embeddings,
    collection_name="it_support"
)

# STEP 3: Define test questions
queries = [
    "I cannot access a particular application because I don't have the required permissions.",
    "How can I retrieve an archived document?",
    "My account renewal is still pending. What should I do?"
]

# STEP 4: Search and display results
for query in queries:

    results = vectorstore.similarity_search_with_score(
        query,
        k=3
    )

    print("\n" + "=" * 70)
    print("USER QUERY:", query)
    print("=" * 70)

    for i, (document, score) in enumerate(results):

        print(f"\nRESULT {i+1}")
        print("SOURCE:", document.metadata["source"])
        print("METADATA:", document.metadata)
        print("DISTANCE:", round(score, 4))
        print("CONTENT:")
        print(document.page_content)
        print("-" * 70)

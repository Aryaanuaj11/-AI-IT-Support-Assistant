from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM

# 1. Load embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 2. Connect to ChromaDB
vectorstore = Chroma(
    persist_directory="./vectorstore",
    embedding_function=embeddings,
    collection_name="it_support"
)

# 3. Connect to Ollama
llm = OllamaLLM(
    model="llama3.2:1b",
    temperature=0,
    num_predict=150,
    repeat_penalty=1.2
)

# 4. Ask the user for a question
query = input("\nEnter your IT support question: ")

# 5. Retrieve relevant documents
results = vectorstore.similarity_search_with_score(
    query,
    k=3
)

print("\nSIMILARITY DISTANCES:")

for document, score in results:
    print("Source:", document.metadata["source"])
    print("Score:", round(score, 4))
    print("-" * 40)

# 6. Filter documents based on similarity distance
THRESHOLD = 1.2

relevant_results = [
    (document, score)
    for document, score in results
    if score <= THRESHOLD
]

print("\nRELEVANT DOCUMENTS FOUND:", len(relevant_results))

# 7. Check whether relevant documentation exists
if not relevant_results:
    print("\nAI SUPPORT ASSISTANT RESPONSE:")
    print(
        "I couldn't find a relevant procedure in the available "
        "IT support documentation. Please contact the appropriate "
        "technical support team."
    )
    raise SystemExit

# 8. Prepare context
context = "\n\n".join(
    document.page_content for document, score in relevant_results
)
print("\n========== CONTEXT SENT TO AI ==========")
print(context)
print("========================================")
# 9. Create a restrictive prompt
prompt = f"""
You are an IT Support Assistant.

Your task is to answer the user's question using ONLY the
provided IT support documentation.

USER QUESTION:
{query}

DOCUMENTATION:
{context}

STRICT RULES:
1. Use only facts and procedures explicitly mentioned in the documentation.
2. Do not add assumptions, examples, technical suggestions or general IT knowledge.
3. Do not invent steps, tools, approval processes or system details.
4. Do not change the meaning or sequence of the documented procedure.
5. If the documentation does not contain enough information,
   clearly state that the available documentation does not provide those details.
6. Keep the answer concise and easy to understand.
7. Present the relevant procedure as numbered steps or bullet points.

ANSWER:
"""
# 10. Generate answer
response = llm.invoke(prompt)

print("\nAI SUPPORT ASSISTANT RESPONSE:")
print(response)

# 11. Display source documents
print("\nSOURCE DOCUMENTS:")

for document, score in relevant_results:
    print("-", document.metadata["source"])

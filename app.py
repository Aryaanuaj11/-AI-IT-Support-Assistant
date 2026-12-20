import streamlit as st
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM
import re


def extract_procedure(context):

    pattern = r"(?im)^\s*(?:STANDARD\s+)?PROCEDURE:\s*$"

    match = re.search(pattern, context)

    if not match:
        return None

    start = match.end()

    ending_pattern = (
        r"(?im)^\s*(?:STANDARD\s+PROCEDURE|PROCEDURE|"
        r"ISSUE|ESCALATION|IMPORTANT NOTES)\s*:\s*$"
    )

    ending = re.search(ending_pattern, context[start:])

    if ending:
        procedure = context[start:start + ending.start()]
    else:
        procedure = context[start:]

    return procedure.strip()


# Page configuration
st.set_page_config(
    page_title="AI IT Support Assistant",
    page_icon="🤖",
    layout="wide"
)

# Application heading
st.title("🤖 AI-Powered IT Support Assistant")
st.caption("Your intelligent assistant for IT support procedures.")


# Load AI components
@st.cache_resource
def load_components():

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = Chroma(
        persist_directory="./vectorstore",
        embedding_function=embeddings,
        collection_name="it_support"
    )

    llm = OllamaLLM(
        model="llama3.2:1b",
        temperature=0,
        num_predict=200,
        repeat_penalty=1.2
    )

    return vectorstore, llm


vectorstore, llm = load_components()


# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []


# Sidebar
with st.sidebar:

    st.header("IT Support Assistant")

    st.write("Ask questions about:")

    st.markdown("""
    - Account access
    - Missing permissions
    - SharePoint procedures
    - Archive retrieval
    - Account renewals
    """)

    st.divider()

    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("sources"):

            with st.expander("📄 Source Documents"):

                for source in message["sources"]:
                    st.write("📄", source)


# Chat input
query = st.chat_input("Ask your IT support question...")


if query:

    # Display user message
    st.session_state.messages.append({
        "role": "user",
        "content": query
    })

    with st.chat_message("user"):
        st.markdown(query)

    # Generate AI response
    with st.chat_message("assistant"):

        with st.spinner("Searching documentation..."):

            results = vectorstore.similarity_search_with_score(
                query,
                k=3
            )

            THRESHOLD = 1.2

            relevant_results = [
                (document, score)
                for document, score in results
                if score <= THRESHOLD
            ]
            # Sort retrieved chunks into original document order
            relevant_results.sort(
                key=lambda item: (
                    item[0].metadata.get("source", ""),
                    item[0].metadata.get("chunk_number", 0)
                )
            )

            # Handle unsupported questions
            if not relevant_results:

                response = (
                    "I couldn't find a relevant procedure in the "
                    "available IT support documentation. Please contact "
                    "the appropriate technical support team."
                )

                sources = []

            else:

                context = "\n\n".join(
                    document.page_content
                    for document, score in relevant_results
                )
                print("\n========== CONTEXT SENT TO LLM ==========")
                print(context)
                print("=========================================")

                prompt = f"""
You are an IT Support Assistant.

USER QUESTION:
{query}

RELEVANT DOCUMENTATION:
{context}

TASK:
Answer the user's question using the relevant documentation.

RULES:
1. Extract only the procedure relevant to the user's question.
2. Present the steps in their original sequence.
3. Do not add information that is not present in the documentation.
4. Do not ask unnecessary follow-up questions.
5. Do not include greetings, introductions or concluding remarks.
6. Do not mention whether documentation is available.
7. Include every relevant step from the documented procedure.
8. Do not skip, combine, or reorder procedural steps.
9. Do not introduce escalation unless the documentation specifies that escalation is necessary.
10. Preserve important actions such as verification, approval coordination and ticket updates.

ANSWER:
"""

                procedure = extract_procedure(context)

                if procedure:
                    response = procedure
                else:
                    response = llm.invoke(prompt)

                sources = list(set(
                    document.metadata["source"]
                    for document, score in relevant_results
                ))

        # Format bullet points
        formatted_response = response.replace(
            "• ", "\n\n- "
        )

        # Display AI response
        st.markdown(formatted_response)

        # Display source documents only when available
        if sources:

            with st.expander("📄 Source Documents"):

                for source in sources:
                    st.write("📄", source)

    # Save assistant response to chat history
    st.session_state.messages.append({
        "role": "assistant",
        "content": formatted_response,
        "sources": sources
    })

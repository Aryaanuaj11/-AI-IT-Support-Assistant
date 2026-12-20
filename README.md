# 🤖 AI-Powered IT Support Assistant

An AI-powered IT Support Assistant built using Python, LangChain, Retrieval-Augmented Generation (RAG), ChromaDB and Ollama.

The application helps users find relevant IT support procedures by retrieving information from a structured knowledge base and presenting the corresponding troubleshooting steps through an interactive Streamlit interface.

## 🚀 Project Overview

This project demonstrates how Retrieval-Augmented Generation (RAG) can be used to build an intelligent IT support knowledge assistant.

Instead of relying entirely on the language model's internal knowledge, the application retrieves relevant information from predefined IT support documents before generating an answer.

The application uses a locally running language model through Ollama.

## ✨ Features

- Natural-language IT support queries.
- Semantic search across IT support documentation.
- Document retrieval using ChromaDB.
- Procedure extraction to preserve the original troubleshooting steps.
- Source document identification.
- Fallback response when relevant documentation is unavailable.
- Interactive chat interface built with Streamlit.
- Local LLM execution using Ollama.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| LangChain | Integration and orchestration |
| Ollama | Local LLM execution |
| Llama 3.2 (1B) | Language model |
| Hugging Face | Text embedding model |
| ChromaDB | Vector database |
| Sentence Transformers | Text embeddings |
| Streamlit | User interface |

## 🧠 How It Works

The application follows a Retrieval-Augmented Generation (RAG) workflow.

1. **Document Loading:** IT support knowledge-base documents are loaded.
2. **Text Splitting:** Documents are divided into smaller chunks using LangChain's RecursiveCharacterTextSplitter.
3. **Embedding Generation:** Hugging Face's Sentence Transformer model converts text chunks into numerical embeddings.
4. **Vector Storage:** Embeddings are stored in ChromaDB.
5. **Semantic Retrieval:** When a user submits a question, the application retrieves relevant document chunks.
6. **Procedure Extraction:** The application extracts the relevant troubleshooting procedure while preserving its original sequence.
7. **Response Generation:** The retrieved procedure is displayed through the Streamlit interface. The local LLM is used when a procedure cannot be extracted.

## 📂 Project Structure

```text
AI_IT_Support_Assistant/
│
├── documents/
│   ├── account_access.txt
│   ├── account_renewal.txt
│   ├── archive_retrieval.txt
│   └── sharepoint_procedures.txt
│
├── app.py
├── ingest.py
├── rag.py
├── search.py
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Aryaanuaj11/-AI-IT-Support-Assistant.git
```

### 2. Navigate to the Project Directory

```bash
cd -AI-IT-Support-Assistant
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

For Windows:

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Install and Run Ollama

Install Ollama and download the required model:

```bash
ollama pull llama3.2:1b
```

### 7. Build the Vector Database

Run:

```bash
python ingest.py
```

This processes the knowledge-base documents and stores their embeddings in ChromaDB.

### 8. Launch the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## 📚 Knowledge Base

The application currently uses four fictional IT support documents covering:

- Account Access and Missing Permissions
- Account and Plan Renewals
- Archive Document Retrieval
- SharePoint Procedures

These documents contain sample support procedures created for this portfolio project.

## 🔮 Future Enhancements

- AI-powered ServiceNow ticket classification.
- Automatic issue categorization.
- Ticket priority suggestions.
- Automated ticket summarization.
- Recommended troubleshooting actions.
- Expanded IT support knowledge base.

## 👩‍💻 Author

Arya Aj

GitHub: https://github.com/Aryaanuaj11

---

**Note:** This is an independent portfolio project developed using fictional IT support documentation. It does not contain actual client records or confidential company procedures.
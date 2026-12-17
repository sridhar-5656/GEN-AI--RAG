# Generative AI Application Using LangChain, Google Gemini & RAG

## Project Overview

This project demonstrates the development of a Python-based Generative AI application using **LangChain and Google Gemini**. It explores how Large Language Models (LLMs), Retrieval-Augmented Generation (RAG), vector databases, conversational memory, and AI agents can be combined to build intelligent applications.

The application processes PDF documents, converts their content into embeddings, stores them in ChromaDB, and retrieves relevant information to generate context-aware responses using Google Gemini.

It also explores conversational memory and custom AI agent tools, including Tavily Search for retrieving external web information.

## Key Features

- **LLM Integration:** Integrated Google Gemini with LangChain to generate natural language responses.
- **PDF Processing:** Extracted text from PDF documents using PyPDF.
- **Text Chunking:** Split large documents into smaller chunks using RecursiveCharacterTextSplitter.
- **Embedding Generation:** Generated vector embeddings using Google's embedding model.
- **Vector Database:** Stored and managed document embeddings using ChromaDB.
- **Semantic Search:** Retrieved relevant document chunks based on user queries.
- **RAG Pipeline:** Used retrieved document context to generate more relevant and context-aware answers.
- **Conversational Memory:** Explored conversation history using LangChain message history.
- **AI Agents and Tools:** Created custom Python tools and explored agent-based workflows.
- **Web Search:** Integrated Tavily Search to retrieve external information from the web.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| LLM | Google Gemini |
| AI Framework | LangChain |
| Embeddings | Google Gemini Embeddings |
| Vector Database | ChromaDB |
| Document Processing | PyPDF |
| Text Splitting | RecursiveCharacterTextSplitter |
| Web Search | Tavily Search |
| Environment Management | Python dotenv |
| Version Control | Git and GitHub |

## RAG Architecture

The Retrieval-Augmented Generation pipeline follows these steps:

1. **Document Loading:** Load PDF documents using PyPDF.
2. **Text Extraction:** Extract textual content from the documents.
3. **Text Splitting:** Divide the extracted text into smaller chunks.
4. **Embedding Generation:** Convert text chunks into numerical vector representations.
5. **Vector Storage:** Store the embeddings in ChromaDB.
6. **User Query:** Accept a question from the user.
7. **Semantic Retrieval:** Search ChromaDB for relevant document chunks.
8. **Context Preparation:** Pass the retrieved information to the LLM through a prompt.
9. **Response Generation:** Google Gemini generates a response using the retrieved context.

## Project Workflow

```text
          PDF Documents
                |
                v
          PDF Loader
                |
                v
          Text Extraction
                |
                v
          Text Splitting
                |
                v
        Gemini Embeddings
                |
                v
           ChromaDB
          (Vector Store)
                |
                v
          User Question
                |
                v
        Semantic Retrieval
                |
                v
        Retrieved Context
                |
                v
         LangChain Prompt
                |
                v
          Google Gemini
                |
                v
        Generated Answer
```

## Project Structure

```text
GEN-AI--RAG/
│
├── Cloud.pdf
├── pdf_loader.py
├── embedding_test.py
├── vector_store.py
├── retriever.py
├── rag_app.py
│
├── chroma_db/
│
├── .env
├── requirements.txt
├── .gitignore
└── README.md
```

*Note: Adjust the structure above to match the actual files in your repository.*

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/sridhar-5656/GEN-AI--RAG.git
```

### 2. Navigate to the Project Directory

```bash
cd GEN-AI--RAG
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure Environment Variables

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
TAVILY_API_KEY=your_tavily_api_key
```

Replace the placeholder values with your API keys.

**Important:** Never upload your `.env` file or expose API keys on GitHub.

### 6. Run the Application

Run the relevant Python script:

```bash
python rag_app.py
```

The exact entry point may differ depending on your implementation.

## Conversational Memory

The project explores LangChain conversational memory using components such as:

- `MessagesPlaceholder`
- `RunnableWithMessageHistory`

These components help maintain conversation history so that the application can use previous messages when handling follow-up questions.

## AI Agents and Tavily Search

The project also explores AI agent workflows using custom Python tools created with LangChain.

Tavily Search provides an external information retrieval capability, allowing an agent workflow to search the web when additional information is needed.

**Note:** PDF-based RAG retrieval and Tavily web search are separate retrieval capabilities unless explicitly combined in the application workflow.

## Learning Outcomes

Through this project, I explored:

- Fundamentals of Large Language Models.
- LangChain components and prompt engineering.
- Retrieval-Augmented Generation architecture.
- Document loading, text chunking, and embedding generation.
- Vector databases and semantic search.
- Conversational memory.
- Custom AI tools and agent workflows.
- External web search integration.

## Future Enhancements

- Develop a user-friendly web interface.
- Support multiple PDF document uploads.
- Improve document retrieval and response accuracy.
- Add source references to generated answers.
- Explore advanced agent workflows.
- Implement authentication and API-based access.

## Author

**B. Venkata Sridhar Reddy**

Computer Science and Engineering

GitHub: https://github.com/sridhar-5656

---

*This project is developed for learning and exploring Generative AI, LLM integration, RAG architecture, and AI agent workflows using Python and LangChain.*

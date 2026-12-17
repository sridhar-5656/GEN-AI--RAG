import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "documents"
CHROMA_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "devops_documents"


def load_config() -> tuple[str, str]:
    """Load and validate required environment variables."""
    load_dotenv(BASE_DIR / ".env")
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing in .env")
    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    return api_key, model


def load_pdfs(docs_dir: Path) -> list[Document]:
    """Load all PDF files from docs_dir into LangChain Document objects."""
    if not docs_dir.exists():
        raise FileNotFoundError(f"Documents folder not found: {docs_dir}")

    pdf_files = sorted(docs_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in: {docs_dir}")

    documents: list[Document] = []
    for pdf_path in pdf_files:
        reader = PdfReader(str(pdf_path))
        for page_num, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                documents.append(
                    Document(
                        page_content=text,
                        metadata={"source": pdf_path.name, "page": page_num},
                    )
                )
    return documents


def split_documents(
    documents: list[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> tuple[list[Document], list[str]]:
    """Split documents into overlapping chunks with deterministic IDs."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(documents)
    ids = [
        f"{chunk.metadata.get('source', 'doc')}:p{chunk.metadata.get('page', 0)}:c{idx}"
        for idx, chunk in enumerate(chunks)
    ]
    return chunks, ids


def index_documents(vector_store: Chroma, docs_dir: Path, rebuild: bool = False) -> int:
    """Populate ChromaDB from PDFs if empty or when rebuild=True."""
    existing_count = vector_store._collection.count()
    if existing_count > 0 and not rebuild:
        return existing_count

    if rebuild and existing_count > 0:
        existing_ids = vector_store.get(include=[])["ids"]
        if existing_ids:
            vector_store.delete(ids=existing_ids)

    print(f"Loading PDFs from {docs_dir}...")
    documents = load_pdfs(docs_dir)
    chunks, ids = split_documents(documents)
    if not chunks:
        raise ValueError("No extractable text found in the PDF documents.")

    print(f"Embedding and storing {len(chunks)} chunks into ChromaDB...")
    batch_size = 100
    for start in range(0, len(chunks), batch_size):
        vector_store.add_documents(
            documents=chunks[start : start + batch_size],
            ids=ids[start : start + batch_size],
        )

    print(f"Indexed {len(chunks)} chunks from {len(documents)} pages.")
    return len(chunks)


def format_docs(documents: list[Document]) -> str:
    """Format retrieved chunks with source and page headers."""
    formatted = []
    for doc in documents:
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        formatted.append(f"[Source: {source} | Page {page}]\n{doc.page_content}")
    return "\n\n---\n\n".join(formatted)


def format_sources(documents: list[Document]) -> list[str]:
    """Return deduplicated 'filename (p. X)' citations in retrieval order."""
    seen: dict[str, list[str]] = {}
    for doc in documents:
        source = str(doc.metadata.get("source", "unknown"))
        page = str(doc.metadata.get("page", "?"))
        pages = seen.setdefault(source, [])
        if page not in pages:
            pages.append(page)
    return [f"{src} (p. {', '.join(pages)})" for src, pages in seen.items()]


def extract_text(output) -> str:
    """Normalize string or content-block output into clean plain text."""
    content = getattr(output, "content", output)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        return "".join(parts).strip()
    return str(content).strip()


def build_rag_chain(llm):
    """Build an LCEL generation chain over retrieved documents and question."""
    prompt = ChatPromptTemplate.from_template(
        """You are a helpful AI assistant.
Answer the question using ONLY the provided context.
If the answer is not in the context, say: "I could not find the answer in the provided documents."

Format your response clearly:
- Summary (1-2 concise sentences)
- Key Points (bullet points if applicable)
- Referenced Pages (cite the source & page numbers from context)

Context:
{context}

Question:
{question}

Answer:"""
    )

    return (
        RunnablePassthrough.assign(context=lambda x: format_docs(x["docs"]))
        | prompt
        | llm
        | StrOutputParser()
    )


def ask_question(retriever, answer_chain, question: str) -> tuple[str, list[str]]:
    """Run retrieval + generation and return clean text plus source citations."""
    docs = retriever.invoke(question)
    if not docs:
        return "No relevant documents were found in the vector database.", []
    raw_answer = answer_chain.invoke({"docs": docs, "question": question})
    return extract_text(raw_answer), format_sources(docs)


def main() -> None:
    api_key, model_name = load_config()
    rebuild = "--rebuild" in sys.argv

    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001",
        google_api_key=api_key,
    )
    llm = ChatGoogleGenerativeAI(
        model=model_name,
        api_key=api_key,
    )

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )

    chunk_count = index_documents(vector_store, DOCS_DIR, rebuild=rebuild)
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4},
    )
    answer_chain = build_rag_chain(llm)

    print("\n================================")
    print("       RAG DOCUMENT ASSISTANT")
    print("================================")
    print(f"Vector DB ready ({chunk_count} chunks indexed).")
    print("Commands: 'rebuild' to re-index PDFs, 'exit' to quit.")

    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nAI: Goodbye!")
            break

        if not question:
            continue
        if question.lower() == "exit":
            print("AI: Goodbye!")
            break
        if question.lower() == "rebuild":
            try:
                chunk_count = index_documents(vector_store, DOCS_DIR, rebuild=True)
                print(f"Re-indexed successfully ({chunk_count} chunks).")
            except Exception as error:
                print("\nError rebuilding index:", error)
            continue

        try:
            answer, sources = ask_question(retriever, answer_chain, question)
            print("\n--------------------------------")
            print("AI Response:")
            print("--------------------------------")
            print(answer)
            if sources:
                print("\nSources:", " | ".join(sources))
            print("--------------------------------")
        except Exception as error:
            print("\nError:", error)


if __name__ == "__main__":
    main()

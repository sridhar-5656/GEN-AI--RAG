
import os

from dotenv import load_dotenv

from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings
)

from langchain_chroma import Chroma

from langchain_core.prompts import ChatPromptTemplate

from langchain_core.output_parsers import StrOutputParser

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

# Initialize LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    api_key=api_key,
    temperature=0.3
)

# Initialize embeddings
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key=api_key
)

# Connect to vector database
vector_store = Chroma(
    collection_name="devops_documents",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)

# Create retriever
retriever = vector_store.as_retriever(
    search_kwargs={"k": 3}
)

# Create prompt
prompt = ChatPromptTemplate.from_template("""
You are a helpful AI assistant.

Answer the question using the following context.

If the answer is not available in the context,
say that you could not find the answer in the documents.

Context:
{context}

Question:
{question}

Answer:
""")

# Create RAG chain
rag_chain = prompt | llm | StrOutputParser()


def ask_question(question):

    # Retrieve relevant documents
    documents = retriever.invoke(question)

    # Combine document content
    context = "\n\n".join(
        document.page_content
        for document in documents
    )

    # Generate answer
    answer = rag_chain.invoke({
        "context": context,
        "question": question
    })

    return answer


# Chat loop
while True:

    question = input("\nYou: ").strip()

    if question.lower() == "exit":
        break

    try:

        answer = ask_question(question)

        print("\nAI:", answer)

    except Exception as error:

        print("\nError:", error)

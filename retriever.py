
import os

from dotenv import load_dotenv

from langchain_google_genai import GoogleGenerativeAIEmbeddings

from langchain_chroma import Chroma

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key=os.getenv("GEMINI_API_KEY")
)

# Connect to existing database
vector_store = Chroma(
    collection_name="devops_documents",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)

# Create retriever
retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)

# Search documents
question = "What is DevOps?"

results = retriever.invoke(question)

for i, document in enumerate(results):

    print(f"\nDocument {i+1}:")
    print(document.page_content)

    print("Metadata:", document.metadata)

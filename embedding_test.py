
import os
from dotenv import load_dotenv

from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key=os.getenv("GEMINI_API_KEY")
)

vector = embeddings.embed_query(
    "What is DevOps?"
)

print("Embedding vector:")
print(vector[:10])

print("Vector dimensions:", len(vector))

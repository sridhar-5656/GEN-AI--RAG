
import os
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.5
)

# Create a prompt template
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an expert technical tutor. "
        "Explain concepts in simple language with examples."
    ),
    ("human", "Explain {topic}")
])

# Create an LLM chain
chain = prompt | llm | StrOutputParser()

# Get user input
topic = input("Enter a topic: ")

# Execute chain
result = chain.invoke({
    "topic": topic
})

print("\nAI Response:\n", result)

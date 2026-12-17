
import os

from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI

from langchain.tools import tool

from langchain.agents import create_agent

load_dotenv()

# Initialize Gemini
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    api_key=os.getenv("GEMINI_API_KEY")
)


# Define calculator tool
@tool
def multiply(a: int, b: int) -> int:
    """Multiply two numbers and return the result."""
    return a * b


@tool
def add(a: int, b: int) -> int:
    """Add two numbers and return the result."""
    return a + b


# Create agent
agent = create_agent(
    model=llm,
    tools=[multiply, add],
    system_prompt=(
        "You are a helpful AI assistant. "
        "Use the calculator tools for mathematical calculations."
    )
)


# Run agent
while True:

    question = input("\nYou: ").strip()

    if question.lower() == "exit":
        break

    try:

        response = agent.invoke({
            "messages": [
                {"role": "user", "content": question}
            ]
        })

        last_content = response["messages"][-1].content
        if isinstance(last_content, list):
            reply = "".join(
                block.get("text", "")
                for block in last_content
                if isinstance(block, dict)
            )
        else:
            reply = str(last_content)

        print("\nAI:", reply)

    except Exception as error:

        print("\nError:", error)


import os
from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch

# Load environment variables
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL")

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY is missing")

if not TAVILY_API_KEY:
    raise ValueError("TAVILY_API_KEY is missing")

if not GEMINI_MODEL:
    raise ValueError("GEMINI_MODEL is missing")

# Initialize Gemini LLM
llm = ChatGoogleGenerativeAI(
    model=GEMINI_MODEL,
    google_api_key=GEMINI_API_KEY,
)

# Initialize Tavily Search
web_search = TavilySearch(
    max_results=5,
    topic="general",
    search_depth="basic"
)

# Create LangChain agent
agent = create_agent(
    model=llm,
    tools=[web_search],
    system_prompt="""
    You are an intelligent AI research assistant.

    You can answer general questions using your knowledge.

    You have access to a web search tool.

    IMPORTANT RULES:

    1. For latest information, current events,
       recent technologies, and changing facts,
       use the web search tool.

    2. Search the internet when the user asks
       you to research or find information online.

    3. Read and analyze the search results.

    4. Provide a clear and useful answer.

    5. Include source URLs in your final answer.

    6. Never invent search results or URLs.

    7. If the search results are insufficient,
       clearly explain the limitation.

    8. Format every response in a clean, structured layout:
       - Summary (1-2 sentences)
       - Key Points / Breakdown (bullet points or numbered steps)
       - Example (when helpful)
       - Sources (bulleted URLs if web search was used)
    """
)

def extract_text(content) -> str:
    """Extract plain text from string or block-list message content."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts).strip()
    return str(content).strip()


print("\n================================")
print("     AI WEB SEARCH ASSISTANT")
print("================================")
print("Ask questions or type 'exit' to stop.")

# Chat loop
while True:

    question = input("\nYou: ").strip()

    if question.lower() == "exit":
        print("AI: Goodbye!")
        break

    if not question:
        continue

    try:

        print("\nAI: Researching your question...")

        response = agent.invoke({
            "messages": [
                {
                    "role": "user",
                    "content": question
                }
            ]
        })

        # Get final AI response
        final_answer = extract_text(response["messages"][-1].content)

        print("\n--------------------------------")
        print("AI Response:")
        print("--------------------------------")
        print(final_answer)
        print("--------------------------------")

    except Exception as error:

        print("\nError:", error)


import os

from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder
)

from langchain_core.runnables.history import (
    RunnableWithMessageHistory
)

from langchain_core.chat_history import InMemoryChatMessageHistory

from langchain_core.output_parsers import StrOutputParser

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    api_key=os.getenv("GEMINI_API_KEY")
)

# Create prompt with conversation history
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful AI assistant."),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{question}")
])

# Create chain
chain = prompt | llm | StrOutputParser()

# Store conversation histories
store = {}

def get_session_history(session_id):

    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()

    return store[session_id]


# Add conversation memory
chat = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="question",
    history_messages_key="history"
)

# Chat loop
session_id = "user-1"

while True:

    question = input("\nYou: ").strip()

    if question.lower() == "exit":
        break

    try:

        response = chat.invoke(
            {"question": question},
            config={
                "configurable": {
                    "session_id": session_id
                }
            }
        )

        print("\nAI:", response)

    except Exception as e:
        print("Error:", e)

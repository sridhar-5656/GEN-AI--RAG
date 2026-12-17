
from langchain_community.document_loaders import PyPDFLoader

# Load PDF document
loader = PyPDFLoader("documents/Cloud.pdf")

documents = loader.load()

print("Total pages:", len(documents))

# Display extracted content
for page in documents:

    print("\nPage content:")
    print(page.page_content[:1000])

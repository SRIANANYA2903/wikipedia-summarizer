import os
from dotenv import load_dotenv
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage

# Load API key
load_dotenv()
os.environ["USER_AGENT"] = "wikipedia-summarizer-app"

# Step 1: Load Wikipedia page
def load_wikipedia(url):
    loader = WebBaseLoader(url)
    documents = loader.load()
    return documents

# Step 2: Split text into small chunks
def split_text(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000,   # smaller chunks
        chunk_overlap=200
    )
    return splitter.split_documents(documents)

# Step 3: Create Groq model
def create_llm():
    return ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0
    )

# Step 4: Summarize (LIMITED CHUNKS ONLY)
def summarize_url(url):
    documents = load_wikipedia(url)
    split_docs = split_text(documents)

    llm = create_llm()

    # Take only first 2 chunks to avoid token overflow
    limited_docs = split_docs[:2]

    combined_text = " ".join([doc.page_content for doc in limited_docs])

    prompt = f"""
Extract important and necessary points from the following Wikipedia content.

Provide:
1. Definition
2. Key Concepts
3. Important Dates
4. Applications
5. Significance

Use bullet points.
Keep it clear and structured.

Content:
{combined_text}
"""

    response = llm.invoke([HumanMessage(content=prompt)])

    return response.content


if __name__ == "__main__":
    url = input("Enter Wikipedia URL: ")
    result = summarize_url(url)

    print("\n========== IMPORTANT POINTS ==========\n")
    print(result)
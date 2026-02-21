import os
import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage

# -------------------- PAGE CONFIG --------------------
st.set_page_config(page_title="Wikipedia Summarizer", layout="centered")

# -------------------- CUSTOM CSS --------------------
st.markdown("""
    <style>
    .stApp {
        background: linear-gradient(to right, #667eea, #764ba2);
        color: white;
    }

    .main-title {
        text-align: center;
        font-size: 42px;
        font-weight: bold;
        margin-bottom: 10px;
    }

    .subtitle {
        text-align: center;
        font-size: 18px;
        margin-bottom: 30px;
    }

    .result-box {
        background-color: rgba(255, 255, 255, 0.1);
        padding: 20px;
        border-radius: 15px;
        backdrop-filter: blur(10px);
        margin-top: 20px;
    }

    div.stButton > button {
        background: linear-gradient(to right, #ff416c, #ff4b2b);
        color: white;
        border-radius: 10px;
        height: 45px;
        width: 100%;
        font-size: 18px;
        font-weight: bold;
        border: none;
    }

    div.stButton > button:hover {
        background: linear-gradient(to right, #ff4b2b, #ff416c);
        color: white;
    }
    </style>
""", unsafe_allow_html=True)

# -------------------- LOAD ENV --------------------
load_dotenv()
os.environ["USER_AGENT"] = "wikipedia-summarizer-app"

# -------------------- CREATE LLM --------------------
def create_llm():
    return ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0
    )

# -------------------- LOAD WIKIPEDIA --------------------
def load_wikipedia(url):
    loader = WebBaseLoader(url)
    documents = loader.load()
    return documents

# -------------------- SPLIT CONTENT --------------------
def split_text(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=200
    )
    return splitter.split_documents(documents)

# -------------------- SUMMARIZE FUNCTION --------------------
def summarize_url(url):
    documents = load_wikipedia(url)
    split_docs = split_text(documents)

    llm = create_llm()

    # Limit chunks to avoid token overflow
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

# -------------------- UI --------------------
st.markdown('<div class="main-title">📚 Wikipedia Important Points Extractor</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Enter a Wikipedia URL and get structured important points instantly</div>', unsafe_allow_html=True)

url = st.text_input("🔗 Enter Wikipedia URL")

if st.button("✨ Generate Summary"):
    if url:
        with st.spinner("Analyzing content... Please wait..."):
            try:
                result = summarize_url(url)

                st.markdown('<div class="result-box">', unsafe_allow_html=True)
                st.subheader("📌 Important Points")
                st.write(result)
                st.markdown('</div>', unsafe_allow_html=True)

            except Exception as e:
                st.error(f"Error: {e}")
    else:
        st.warning("⚠ Please enter a valid Wikipedia URL.")
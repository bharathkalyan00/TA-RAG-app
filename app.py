from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_core.runnables import RunnablePassthrough
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.output_parsers import StrOutputParser
import streamlit as st
import os
from dotenv import load_dotenv
from langchain_community.document_loaders.sitemap import SitemapLoader
import time
from pinecone import Pinecone
from langchain_pinecone import PineconeVectorStore

load_dotenv()

print("API KEY:", os.getenv("GOOGLE_API_KEY"))
# os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")
# os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")
# os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")
# os.environ["LANGCHAIN_TRACING_V2"] = "true"
# os.environ["PINECONE_API_KEY"] = os.environ("PINECONE_API_KEY")


sitemaps = [
    "https://www.tigeranalytics.com/page-sitemap.xml",
    "https://www.tigeranalytics.com/case-study-sitemap.xml",
    "https://www.tigeranalytics.com/blog-sitemap.xml",
    "https://www.tigeranalytics.com/awards-sitemap.xml",
    "https://www.tigeranalytics.com/white-paper-sitemap.xml",
]

all_docs = []

for sitemap in sitemaps:
    print(f"Loading: {sitemap}")
    try:
        loader = SitemapLoader(web_path=sitemap, requests_per_second=1)
        docs = loader.load()
        all_docs.extend(docs)
        print(f" {len(docs)} pages loaded")
        time.sleep(2)
    except Exception as e:
        print(f" Failed: {e}")
        continue

print(f"Total: {len(all_docs)} loaded")


# chunking
chunks = RecursiveCharacterTextSplitter(
    chunk_size=500, chunk_overlap=20
).split_documents(all_docs)

# embeddings
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    task_type="retrieval_document",
)

# llm
llm = ChatGroq(model="llama-3.3-70b-versatile")

# vector store
db = PineconeVectorStore.from_documents(chunks, embeddings, index_name="tiger-rag")

# retriever
retriever = db.as_retriever()


# chat template
template = ChatPromptTemplate.from_template("""
            Provide an answer to the question only within the given context. Say you don't know if it is out of context.
            Context : {Context}
            Question : {Question}
""")

# chain

chain = (
    {"Context": retriever, "Question": RunnablePassthrough()}
    | template
    | llm
    | StrOutputParser()
)


st.title("Welcome to the Tiger bot!")
query = st.text_input("Hi! What would you like to know about our org?")

if query:
    res = chain.invoke(query)
    st.write(res)

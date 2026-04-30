import streamlit as st
from langchain_community.document_loaders.pdf import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import requests

st.set_page_config(page_title="AI PDF Assistant", layout="wide")

st.title("📄 AI Document Assistant (RAG)")

# Upload PDF
uploaded_file = st.file_uploader("Upload your PDF", type="pdf")

if uploaded_file:
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.read())

    st.success("PDF uploaded successfully!")

    # Load & process PDF
    loader = PyPDFLoader("temp.pdf")
    documents = loader.load()

    splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    db = FAISS.from_documents(docs, embeddings)

    # User input
    query = st.text_input("Ask a question from the PDF")

    if query:
        results = db.similarity_search(query, k=3)
        context = "\n".join([doc.page_content for doc in results])

        prompt = f"""
        Answer using the following context:
        {context}

        Question: {query}
        """

        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "tinyllama",
                "prompt": prompt,
                "stream": False
            }
        )

        data = response.json()
        answer = data.get("response", "Error")

        st.subheader("🤖 Answer")
        st.write(answer)
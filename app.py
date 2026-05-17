import streamlit as st
from pdf_loader import load_pdf
from chunker import chunk_text
from embeddings import get_embeddings
from pinecone_db import upload_to_pinecone
from retriever import retrieve
from generator import generate_answer

st.title("RAG PDF Chatbot")

uploaded_file = st.file_uploader("Upload PDF", type="pdf")

if uploaded_file:
    text = load_pdf(uploaded_file)
    chunks = chunk_text(text)
    vectors = get_embeddings(chunks)
    upload_to_pinecone(vectors, chunks)

    st.success("PDF processed successfully!")

query = st.text_input("Ask a question")

if query:
    results = retrieve(query)
    answer = generate_answer(query, results)

    st.write("### Answer:")
    st.write(answer)

    st.write("### Sources:")
    for r in results:
        st.write(r['metadata']['text'])

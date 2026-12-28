import streamlit as st
import os
from dotenv import load_dotenv
from pypdf import PdfReader
from google import genai
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss

load_dotenv()

st.title("📄 Chat With Your PDF - RAG Chatbot")
st.write("Upload a PDF and ask questions from it.")

uploaded_file = st.file_uploader("Upload your PDF here", type="pdf")

if uploaded_file is not None:
    reader = PdfReader(uploaded_file)
    full_text = ""
    for page in reader.pages:
        full_text += page.extract_text() or ""

    st.success(f"PDF read successfully! Total {len(full_text)} characters found.")

    chunks = [full_text[i:i+500] for i in range(0, len(full_text), 500)]
    
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(chunks)
    embeddings = np.array(embeddings).astype("float32")
    
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    
    st.success("PDF is ready! Now ask your question.")

    question = st.text_input("Ask your question:")
    button = st.button("Get Answer")

    if button and question:
        q_embedding = model.encode([question])
        q_embedding = np.array(q_embedding).astype("float32")
        distances, indices = index.search(q_embedding, 3)
        
        context = ""
        for idx in indices[0]:
            context += chunks[idx] + "\n"
        
        client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        
        prompt = f"Answer only from the given Context in English. If the answer is not in the context, say 'Not found in this PDF'.\n\nContext:\n{context}\n\nQuestion: {question}"
        
        response = client.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt)
        
        st.write("**Answer:**")
        st.write(response.text)
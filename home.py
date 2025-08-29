import streamlit as st
import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import requests
import fitz  # This should now work
print(fitz.__doc__)

# Placeholder IBM Watson/Mixtral inference request (replace with your implementation)
def generate_answer_ibm(context, question):
    # Replace this stub with IBM Watsonx API interaction (Mixtral-8x7B-Instruct)
    payload = {
        "inputs": {
            "context": context,
            "question": question
        }
    }
    response = requests.post("YOUR_IBM_WATSON_ENDPOINT", json=payload, headers={"Authorization": "Bearer YOUR_API_TOKEN"})
    return response.json()['result']


st.set_page_config(page_title="StudyMate", layout="wide")
st.title("📘 StudyMate: PDF-based AI Q&A for Students")

uploaded_files = st.file_uploader("Upload your PDFs", type=["pdf"], accept_multiple_files=True)

if uploaded_files:
    docs = []
    for uploaded_file in uploaded_files:
        with fitz.open(stream=uploaded_file.read(), filetype="pdf") as doc:
            text = ""
            for page in doc:
                text += page.get_text()
            docs.append(text)

    # Chunking
    chunk_size = 500
    chunks = []
    for doc in docs:
        for i in range(0, len(doc), chunk_size):
            chunks.append(doc[i:i+chunk_size])

    # Embeddings
    st.info("Embedding text chunks and building FAISS index...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = model.encode(chunks)
    dimension = embeddings.shape[1]
    faiss_index = faiss.IndexFlatL2(dimension)
    faiss_index.add(np.array(embeddings))

    # User Question Input
    question = st.text_input("Ask a question about your study materials:")
    if question:
        question_emb = model.encode([question])
        D, I = faiss_index.search(np.array(question_emb), k=5)
        context = "\n\n".join([chunks[idx] for idx in I])
        st.subheader("AI-Generated Answer:")

        # Generate Answer using IBM Watsonx/Mixtral model
        try:
            answer = generate_answer_ibm(context, question)
            st.write(answer)
            with st.expander("Context Chunks Referenced"):
                for idx in I:
                    st.markdown(f"**Chunk {idx+1}:**\n{chunks[idx][:350]}...")
        except Exception as e:
            st.error(f"Error in answer generation: {e}")

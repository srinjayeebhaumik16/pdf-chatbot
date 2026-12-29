# PDF Chatbot - RAG Chatbot

A Python-based question-answering chatbot that allows users to upload a PDF and ask questions about its content.

## How it works
1. Reads PDF text using PyPDF
2. Splits text into chunks of 500 characters
3. Converts chunks into embeddings using Sentence Transformers (all-MiniLM-L6-v2)
4. Uses FAISS to retrieve the top 3 most relevant chunks for a question
5. Sends only the retrieved context to Google Gemini (Gemini 3.5 Flash-Lite) to generate an answer

## Technologies Used
- Python
- Streamlit
- PyPDF
- Sentence Transformers
- FAISS
- Google Gemini API

## How to Run
1. Install requirements: `pip install -r requirements.txt`
2. Create a `.env` file with `GEMINI_API_KEY=your_key`
3. Run: `streamlit run app.py`

## Future Improvements
- Show the page number of the answer source
- Support multiple PDF files
- Improve answer accuracy

## Author
Srinjayee Bhaumik
B.Tech CSE (AI & ML), KIIT
GitHub: https://github.com/srinjayeebhaumik16

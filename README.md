# Doc-Assistant

A RAG (Retrieval-Augmented Generation) app that answers questions about your PDF, Word and text files, and shows the source passages.

## Features
- Upload multiple PDF, DOCX or TXT files
- Hybrid search: keyword (BM25) and vector search
- Answers grounded in the uploaded documents
- Source citations with file name and page number (PDF)

## How it works
Upload → text extraction → chunking (1000 characters, 200 overlap) → Gemini embeddings → ChromaDB and BM25 retrieval → Gemini answer with sources

## Tech stack
Python 3.12, Streamlit, LangChain, ChromaDB, Google Gemini

## Run locally
```bash
git clone https://github.com/AkKailash01/Doc-Assistant.git
cd Doc-Assistant
python -m venv venv
venv\Scripts\activate        # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file containing `GOOGLE_API_KEY=your_key`, then run:

```bash
streamlit run app.py
```

A sample document is in `sample_data/`.

## Limitations
- Scanned PDFs without a text layer aren't supported
- The index is held in memory and rebuilt after a restart
- Don't upload confidential documents to the demo

## Planned
- Retrieval evaluation (recall, precision, MRR, faithfulness)
- Reranking

## License
MIT
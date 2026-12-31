import streamlit as st
import os
import tempfile
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
import uuid
from dotenv import load_dotenv
import re
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever

load_dotenv()

st.set_page_config(page_title="AI Document Assistant", page_icon="📄")
st.title("AI Document Assistant")
st.caption("Demo app: please don't upload confidential documents.")

# 1. Read the API key from .env (local) or the host's secrets (deployed)
api_key = os.environ.get("GOOGLE_API_KEY")

if not api_key:
    st.warning("GOOGLE_API_KEY not found. Add it to your .env file or your host's secrets.")
    st.stop()

# 2. Sidebar for Document Uploads
st.sidebar.header("Document Upload")
uploaded_files = st.sidebar.file_uploader(
    "Upload PDFs, Word docs, or Text files", 
    type=["pdf", "docx", "txt"], 
    accept_multiple_files=True
)
sample = "sample_data/ev_battery_guide.pdf"   
if os.path.exists(sample):
    with open(sample, "rb") as f:
        st.sidebar.download_button("Download a sample document", f, file_name="ev_battery_guide.pdf")

@st.cache_resource(show_spinner="Processing and Indexing Documents...", max_entries=3, ttl=3600)
def process_uploaded_files(files):
    documents = []
    
    with tempfile.TemporaryDirectory() as temp_dir:
        for file in files:
            temp_filepath = os.path.join(temp_dir, file.name)
            with open(temp_filepath, "wb") as f:
                f.write(file.getbuffer())
            
            if file.name.endswith(".pdf"):
                loader = PyPDFLoader(temp_filepath)
            elif file.name.endswith(".docx"):
                loader = Docx2txtLoader(temp_filepath)
            elif file.name.endswith(".txt"):
                loader = TextLoader(temp_filepath)
            else:
                continue
                
            docs = loader.load()
            for doc in docs:
                doc.metadata["source"] = file.name
            documents.extend(docs)

    # Chunking
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)

    # In-memory Vector Database
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=api_key
    )
    vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name=f"docs-{uuid.uuid4().hex}"
    )
    vector = vectorstore.as_retriever(search_kwargs={"k": 6})
    keyword = BM25Retriever.from_documents(
        chunks,
        preprocess_func=lambda t: re.findall(r"\w+", t.lower())
    )
    keyword.k = 6
    return EnsembleRetriever(retrievers=[keyword, vector], weights=[0.5, 0.5])

# 3. Main Interface Logic
if uploaded_files:
    retriever = process_uploaded_files(uploaded_files)
    st.sidebar.success(f"Indexed {len(uploaded_files)} file(s) successfully!")

    llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=0, google_api_key=api_key, timeout=60, max_retries=3)
    
    prompt = PromptTemplate.from_template("""
    Answer the question based ONLY on the following context.
    If the context doesn't contain the answer, say "I don't have enough information."
    Include every point in the context that answers the question, and leave out unrelated details.
    Cite the passages you used by their numbers, like [1].

    Context: {context}
    Question: {question}

    Answer:
    """)

    def format_docs(docs):
        return "\n\n".join(f"[{i}] {doc.page_content}" for i, doc in enumerate(docs, 1))

    def show_sources(docs):
        if not docs:
            return
        with st.expander("Sources"):
            for doc in docs:
                label = doc.metadata["source"]
                if "page" in doc.metadata:
                    label += f", page {doc.metadata['page'] + 1}"
                st.markdown(f"**{label}**")
                st.text(doc.page_content)

    answer_chain = prompt | llm | StrOutputParser()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            show_sources(message.get("sources"))

    if user_query := st.chat_input("Ask a question about your documents..."):
        st.chat_message("user").markdown(user_query)
        st.session_state.messages.append({"role": "user", "content": user_query})

        with st.chat_message("assistant"):
            with st.spinner("Searching documents..."):
                docs = retriever.invoke(user_query)[:8]
                try:
                    response = answer_chain.invoke(
                        {"context": format_docs(docs), "question": user_query}
                    )
                except Exception as e:
                    print(e)
                    st.error("Gemini couldn't answer right now. Please try again.")
                    st.stop()      
            cited = {int(n)
                     for group in re.findall(r"\[([\d,\s]+)\]", response)
                     for n in re.findall(r"\d+", group)}
            docs = [doc for i, doc in enumerate(docs, 1) if i in cited]
            response = re.sub(r"\s*\[\d+(?:\s*,\s*\d+)*\]", "", response)
            st.markdown(response)
            show_sources(docs)

        st.session_state.messages.append(
            {"role": "assistant", "content": response, "sources": docs}
        )

else:
    st.info("Please upload one or more documents in the sidebar to get started.")
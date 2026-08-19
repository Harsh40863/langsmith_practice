import os
from dotenv import load_dotenv

from langsmith import traceable

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_mistralai import ChatMistralAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import (
    RunnableParallel,
    RunnablePassthrough,
    RunnableLambda,
    RunnableConfig,
)
from langchain_core.output_parsers import StrOutputParser


load_dotenv()

PDF_PATH = "islr.pdf"


# --------------------------------------------------
# Load PDF
# --------------------------------------------------

@traceable(name="load_pdf")
def load_pdf(path: str):
    loader = PyPDFLoader(path)
    return loader.load()


# --------------------------------------------------
# Split documents
# --------------------------------------------------

@traceable(name="split_documents")
def split_documents(docs, chunk_size=1000, chunk_overlap=150):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    return splitter.split_documents(docs)


# --------------------------------------------------
# Build FAISS vector store
# --------------------------------------------------

@traceable(name="build_vectorstore")
def build_vectorstore(splits):

    # Free/local Hugging Face embedding model
    emb = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en-v1.5"
    )

    return FAISS.from_documents(splits, emb)


# --------------------------------------------------
# Setup pipeline
# --------------------------------------------------

@traceable(
    name="setup_pipeline",
    tags=["setup"]
)
def setup_pipeline(
    pdf_path: str,
    chunk_size=1000,
    chunk_overlap=150
):

    docs = load_pdf(pdf_path)

    splits = split_documents(
        docs,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    vectorstore = build_vectorstore(splits)

    return vectorstore


# --------------------------------------------------
# Mistral LLM
# --------------------------------------------------

llm = ChatMistralAI(
    model_name="mistral-small-latest",
    temperature=0
)


# --------------------------------------------------
# Prompt
# --------------------------------------------------

prompt = ChatPromptTemplate.from_messages([

    (
        "system",
        """
        Answer ONLY from the provided context.

        If the answer cannot be found in the context,
        say "I don't know."

        Do not use outside knowledge.
        """
    ),

    (
        "human",
        """
        Question: {question}

        Context:
        {context}
        """
    )
])


# --------------------------------------------------
# Format retrieved documents
# --------------------------------------------------

def format_docs(docs):

    return "\n\n".join(
        doc.page_content
        for doc in docs
    )


# --------------------------------------------------
# Complete RAG pipeline
# --------------------------------------------------

@traceable(name="pdf_rag_full_run")
def setup_pipeline_and_query(
    pdf_path: str,
    question: str
):

    # 1. Load PDF → split → embeddings → FAISS
    vectorstore = setup_pipeline(
        pdf_path,
        chunk_size=1000,
        chunk_overlap=150
    )

    # 2. Retriever
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )

    # 3. Retrieve context + pass question
    parallel = RunnableParallel({

        "context": (
            retriever
            | RunnableLambda(format_docs)
        ),

        "question": RunnablePassthrough(),

    })

    # 4. Complete RAG chain
    chain = (
        parallel
        | prompt
        | llm
        | StrOutputParser()
    )

    # LangSmith configuration
    lc_config: RunnableConfig = {
        "run_name": "pdf_rag_query"
    }

    return chain.invoke(
        question,
        config=lc_config
    )


# --------------------------------------------------
# CLI
# --------------------------------------------------

if __name__ == "__main__":

    print(
        "PDF RAG ready. Ask a question "
        "(or Ctrl+C to exit)."
    )

    q = input("\nQ: ").strip()

    ans = setup_pipeline_and_query(
        PDF_PATH,
        q
    )

    print("\nA:", ans)

import os
import json
import hashlib
from pathlib import Path

from dotenv import load_dotenv
from langsmith import traceable

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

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

INDEX_ROOT = Path(".indices")
INDEX_ROOT.mkdir(exist_ok=True)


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
def split_documents(
    docs,
    chunk_size=1000,
    chunk_overlap=150
):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    return splitter.split_documents(docs)


# --------------------------------------------------
# Build vector store
# --------------------------------------------------

@traceable(name="build_vectorstore")
def build_vectorstore(
    splits,
    embed_model_name: str
):

    emb = HuggingFaceEmbeddings(
        model_name=embed_model_name
    )

    return FAISS.from_documents(
        splits,
        emb
    )


# --------------------------------------------------
# File fingerprint
# --------------------------------------------------

def _file_fingerprint(path: str) -> dict:

    p = Path(path)

    h = hashlib.sha256()

    with p.open("rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(chunk)

    return {
        "sha256": h.hexdigest(),
        "size": p.stat().st_size,
        "mtime": int(p.stat().st_mtime)
    }


# --------------------------------------------------
# Generate cache key
# --------------------------------------------------

def _index_key(
    pdf_path: str,
    chunk_size: int,
    chunk_overlap: int,
    embed_model_name: str
) -> str:

    meta = {

        "pdf_fingerprint":
            _file_fingerprint(pdf_path),

        "chunk_size":
            chunk_size,

        "chunk_overlap":
            chunk_overlap,

        "embedding_model":
            embed_model_name,

        "format":
            "v1",
    }

    return hashlib.sha256(
        json.dumps(
            meta,
            sort_keys=True
        ).encode("utf-8")
    ).hexdigest()


# --------------------------------------------------
# Load existing FAISS index
# --------------------------------------------------

@traceable(
    name="load_index",
    tags=["index"]
)
def load_index_run(
    index_dir: Path,
    embed_model_name: str
):

    emb = HuggingFaceEmbeddings(
        model_name=embed_model_name
    )

    return FAISS.load_local(
        str(index_dir),
        emb,
        allow_dangerous_deserialization=True
    )


# --------------------------------------------------
# Build FAISS index
# --------------------------------------------------

@traceable(
    name="build_index",
    tags=["index"]
)
def build_index_run(
    pdf_path: str,
    index_dir: Path,
    chunk_size: int,
    chunk_overlap: int,
    embed_model_name: str
):

    docs = load_pdf(pdf_path)

    splits = split_documents(
        docs,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    vs = build_vectorstore(
        splits,
        embed_model_name
    )

    index_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    vs.save_local(
        str(index_dir)
    )

    # Save metadata
    (index_dir / "meta.json").write_text(
        json.dumps(
            {
                "pdf_path":
                    os.path.abspath(pdf_path),

                "chunk_size":
                    chunk_size,

                "chunk_overlap":
                    chunk_overlap,

                "embedding_model":
                    embed_model_name,
            },
            indent=2
        )
    )

    return vs


# --------------------------------------------------
# Load OR build index
# --------------------------------------------------

def load_or_build_index(
    pdf_path: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,

    # Hugging Face embedding model
    embed_model_name: str =
        "BAAI/bge-small-en-v1.5",

    force_rebuild: bool = False,
):

    key = _index_key(
        pdf_path,
        chunk_size,
        chunk_overlap,
        embed_model_name
    )

    index_dir = INDEX_ROOT / key

    cache_hit = (
        index_dir.exists()
        and not force_rebuild
    )

    if cache_hit:

        return load_index_run(
            index_dir,
            embed_model_name
        )

    else:

        return build_index_run(
            pdf_path,
            index_dir,
            chunk_size,
            chunk_overlap,
            embed_model_name
        )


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

        If the answer is not found in the context,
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
# Format documents
# --------------------------------------------------

def format_docs(docs):

    return "\n\n".join(
        d.page_content
        for d in docs
    )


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
    chunk_overlap=150,

    embed_model_name=
        "BAAI/bge-small-en-v1.5",

    force_rebuild=False
):

    return load_or_build_index(

        pdf_path=pdf_path,

        chunk_size=chunk_size,

        chunk_overlap=chunk_overlap,

        embed_model_name=
            embed_model_name,

        force_rebuild=
            force_rebuild
    )


# --------------------------------------------------
# Complete RAG pipeline
# --------------------------------------------------

@traceable(
    name="pdf_rag_full_run"
)
def setup_pipeline_and_query(
    pdf_path: str,
    question: str,

    chunk_size: int = 1000,
    chunk_overlap: int = 150,

    embed_model_name:
        str = "BAAI/bge-small-en-v1.5",

    force_rebuild: bool = False,
):

    # Load existing index OR create it
    vectorstore = setup_pipeline(

        pdf_path,

        chunk_size,

        chunk_overlap,

        embed_model_name,

        force_rebuild
    )

    # Retriever
    retriever = vectorstore.as_retriever(

        search_type="similarity",

        search_kwargs={
            "k": 4
        }
    )

    # Retrieve context + question
    parallel = RunnableParallel({

        "context":
            retriever
            | RunnableLambda(format_docs),

        "question":
            RunnablePassthrough(),
    })

    # RAG chain
    chain = (
        parallel
        | prompt
        | llm
        | StrOutputParser()
    )

    # LangSmith config
    lc_config: RunnableConfig = {

        "run_name":
            "pdf_rag_query",

        "tags":
            ["qa"],

        "metadata":
            {
                "k": 4
            }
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
        "PDF RAG ready. "
        "Ask a question "
        "(or Ctrl+C to exit)."
    )

    q = input(
        "\nQ: "
    ).strip()

    ans = setup_pipeline_and_query(
        PDF_PATH,
        q
    )

    print(
        "\nA:",
        ans
    )
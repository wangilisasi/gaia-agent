"""Ingest metadata.jsonl into Supabase for RAG.

Usage:
    python ingest.py

This script reads the GAIA benchmark questions from metadata.jsonl and stores them
in Supabase with embeddings for similarity search. The Question field is stored
in the content column (for embedding/search), and all other fields are stored
in the metadata column.
"""
import json
import os
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import SupabaseVectorStore
from supabase.client import create_client

load_dotenv()


def load_documents(filepath: str = "metadata.jsonl") -> list[Document]:
    """Load JSONL file and convert to LangChain Documents."""
    documents = []
    
    with open(filepath, "r") as f:
        for line in f:
            item = json.loads(line)
            
            # Question goes into content (for similarity search)
            content = item["Question"]
            
            # Everything else goes into metadata
            metadata = {
                "task_id": item["task_id"],
                "level": item["Level"],
                "final_answer": item["Final answer"],
                "file_name": item.get("file_name", ""),
                "annotator_metadata": item.get("Annotator Metadata", {})
            }
            
            documents.append(Document(page_content=content, metadata=metadata))
    
    return documents


def ingest_to_supabase(documents: list[Document]) -> SupabaseVectorStore:
    """Embed documents and insert into Supabase."""
    supabase = create_client(
        os.environ["SUPABASE_URL"],
        os.environ["SUPABASE_KEY"]
    )
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-mpnet-base-v2"
    )
    
    vector_store = SupabaseVectorStore.from_documents(
        documents,
        embeddings,
        client=supabase,
        table_name="documents",
        query_name="match_documents_langchain",
    )
    
    return vector_store


def main():
    print("Loading documents from metadata.jsonl...")
    documents = load_documents()
    print(f"Loaded {len(documents)} documents")
    
    print("Embedding and inserting into Supabase...")
    ingest_to_supabase(documents)
    print("Done! Documents inserted with embeddings.")


if __name__ == "__main__":
    main()

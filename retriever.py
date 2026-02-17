"""Retriever node for similar question search using Supabase vector store."""
import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from supabase import create_client, Client
from langchain_core.documents import Document

load_dotenv()

# Build embeddings
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")  # dim=768

# Initialize Supabase client
supabase: Client = create_client(
    os.environ.get("SUPABASE_URL"), 
    os.environ.get("SUPABASE_KEY")
)


class SupabaseVectorStoreRetriever:
    """Custom retriever that works with Supabase v2.x API."""
    
    def __init__(self, client: Client, embeddings, table_name: str, query_name: str):
        self.client = client
        self.embeddings = embeddings
        self.table_name = table_name
        self.query_name = query_name
    
    def similarity_search(self, query: str, k: int = 1, match_threshold: float = 0.5) -> list[Document]:
        """Search for similar documents using Supabase RPC."""
        # Generate embedding for the query
        query_embedding = self.embeddings.embed_query(query)
        
        # Call the Supabase RPC function
        response = self.client.rpc(
            self.query_name,
            {
                "query_embedding": query_embedding,
                "match_count": k,
                "match_threshold": match_threshold,
            }
        ).execute()
        
        # Convert results to LangChain Document objects
        documents = []
        for item in response.data:
            doc = Document(
                page_content=item.get("content", ""),
                metadata=item.get("metadata", {}),
            )
            documents.append(doc)
        
        return documents


# Create vector store instance
vector_store = SupabaseVectorStoreRetriever(
    client=supabase,
    embeddings=embeddings,
    table_name="documents",
    query_name="match_documents_langchain",
)

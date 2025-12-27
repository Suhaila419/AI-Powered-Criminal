"""
Main RAG system implementation
"""
import argparse
from typing import List
from tqdm import tqdm

import config
from data_loader import DataLoader, Document
from text_chunker import TextChunker
from embeddings import EmbeddingGenerator, VectorStore, ChromaVectorStore


class RAGSystem:
    """Complete RAG system for document retrieval"""
    
    def __init__(self, use_chroma: bool = True):
        self.data_loader = DataLoader(config.DATA_DIRS, config.PDF_FILES)
        self.text_chunker = TextChunker(config.CHUNK_SIZE, config.CHUNK_OVERLAP)
        self.embedding_generator = EmbeddingGenerator(config.EMBEDDING_MODEL)
        
        # Choose vector store
        if use_chroma:
            self.vector_store = ChromaVectorStore(config.VECTOR_STORE_PATH)
        else:
            self.vector_store = VectorStore(config.VECTOR_STORE_PATH)
        
        self.use_chroma = use_chroma
        
    def build_index(self):
        """Build the complete RAG index from data"""
        print("=" * 60)
        print("Building RAG Index")
        print("=" * 60)
        
        # Step 1: Load all documents
        print("\n[1/4] Loading documents...")
        documents = self.data_loader.load_all_documents()
        
        if not documents:
            print("No documents found. Please check your data directories.")
            return
        
        # Step 2: Chunk documents
        print(f"\n[2/4] Chunking documents (chunk_size={config.CHUNK_SIZE}, overlap={config.CHUNK_OVERLAP})...")
        chunked_documents = self.text_chunker.chunk_documents(documents)
        print(f"Created {len(chunked_documents)} chunks from {len(documents)} documents")
        
        # Step 3: Generate embeddings
        print("\n[3/4] Generating embeddings...")
        texts = [doc.page_content for doc in chunked_documents]
        embeddings = self.embedding_generator.generate_embeddings(texts)
        print(f"Generated embeddings shape: {embeddings.shape}")
        
        # Step 4: Store in vector database
        print("\n[4/4] Storing in vector database...")
        self.vector_store.add_documents(chunked_documents, embeddings)
        
        if not self.use_chroma:
            self.vector_store.save()
        
        print("\n" + "=" * 60)
        print("RAG Index built successfully!")
        print("=" * 60)
        print(f"Total chunks indexed: {len(chunked_documents)}")
        print(f"Vector store location: {config.VECTOR_STORE_PATH}")
        
    def search(self, query: str, top_k: int = None) -> List[tuple]:
        """Search for relevant documents"""
        if top_k is None:
            top_k = config.TOP_K_RESULTS
        
        # Generate query embedding
        query_embedding = self.embedding_generator.generate_embeddings([query])[0]
        
        # Search in vector store
        results = self.vector_store.similarity_search(query_embedding, top_k)
        
        return results
    
    def load_index(self):
        """Load existing index from disk"""
        if not self.use_chroma:
            return self.vector_store.load()
        else:
            count = self.vector_store.get_count()
            if count > 0:
                print(f"Loaded existing ChromaDB with {count} documents")
                return True
            return False


def main():
    """Main function to build and test the RAG system"""
    parser = argparse.ArgumentParser(description="RAG System for Criminal Law Documents")
    parser.add_argument("--build", action="store_true", help="Build the RAG index")
    parser.add_argument("--query", type=str, help="Query the RAG system")
    parser.add_argument("--top-k", type=int, default=5, help="Number of results to return")
    parser.add_argument("--use-simple-store", action="store_true", help="Use simple vector store instead of ChromaDB")
    
    args = parser.parse_args()
    
    # Initialize RAG system
    use_chroma = not args.use_simple_store
    rag = RAGSystem(use_chroma=use_chroma)
    
    if args.build:
        # Build the index
        rag.build_index()
        
    elif args.query:
        # Load index and perform search
        print("Loading RAG index...")
        if not rag.load_index():
            print("No existing index found. Please build the index first with --build flag.")
            return
        
        print(f"\nQuery: {args.query}")
        print("=" * 60)
        
        results = rag.search(args.query, args.top_k)
        
        if not results:
            print("No results found.")
            return
        
        print(f"\nTop {len(results)} results:\n")
        
        for i, (doc, score) in enumerate(results, 1):
            print(f"Result {i} (Similarity: {score:.4f})")
            print("-" * 60)
            print(f"Content: {doc.page_content[:300]}...")
            print(f"Metadata: {doc.metadata}")
            print()
    
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

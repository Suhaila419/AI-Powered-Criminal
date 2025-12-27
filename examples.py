"""
Example usage of the RAG system
This demonstrates how to use the RAG system programmatically
"""

# Example 1: Building the RAG index
def example_build_index():
    """Build the RAG index from all data files"""
    from rag_system import RAGSystem
    
    print("Building RAG index...")
    rag = RAGSystem(use_chroma=True)
    rag.build_index()
    print("Index built successfully!")


# Example 2: Searching for documents
def example_search():
    """Search for relevant documents"""
    from rag_system import RAGSystem
    
    # Initialize and load index
    rag = RAGSystem(use_chroma=True)
    
    if not rag.load_index():
        print("No index found. Please build the index first.")
        return
    
    # Search with Arabic query
    query = "ما هي عقوبة الابتزاز الإلكتروني؟"
    print(f"Query: {query}")
    
    results = rag.search(query, top_k=3)
    
    print(f"\nFound {len(results)} results:\n")
    
    for i, (doc, score) in enumerate(results, 1):
        print(f"Result {i} (Score: {score:.4f})")
        print(f"Content: {doc.page_content[:200]}...")
        print(f"Source: {doc.metadata.get('source', 'Unknown')}")
        print()


# Example 3: Using the data loader separately
def example_data_loader():
    """Use the data loader independently"""
    from data_loader import DataLoader
    import config
    
    loader = DataLoader(config.DATA_DIRS, config.PDF_FILES)
    documents = loader.load_all_documents()
    
    print(f"Loaded {len(documents)} documents")
    
    # Print first few documents
    for i, doc in enumerate(documents[:3], 1):
        print(f"\nDocument {i}:")
        print(f"  Content: {doc.page_content[:150]}...")
        print(f"  Metadata: {doc.metadata}")


# Example 4: Using the text chunker separately
def example_text_chunker():
    """Use the text chunker independently"""
    from text_chunker import TextChunker
    from data_loader import Document
    
    # Sample document
    doc = Document(
        content="هذا نص طويل يحتاج إلى تقسيم. " * 50,
        metadata={"source": "example.txt"}
    )
    
    chunker = TextChunker(chunk_size=200, chunk_overlap=50)
    chunks = chunker.chunk_documents([doc])
    
    print(f"Original document: 1 document")
    print(f"After chunking: {len(chunks)} chunks")
    
    for i, chunk in enumerate(chunks[:3], 1):
        print(f"\nChunk {i}:")
        print(f"  Length: {len(chunk.page_content)}")
        print(f"  Content: {chunk.page_content[:100]}...")


# Example 5: Custom configuration
def example_custom_config():
    """Use custom configuration"""
    from rag_system import RAGSystem
    import config
    
    # Modify configuration
    config.CHUNK_SIZE = 500
    config.CHUNK_OVERLAP = 100
    config.TOP_K_RESULTS = 10
    
    # Initialize with custom config
    rag = RAGSystem(use_chroma=True)
    
    print(f"Chunk size: {config.CHUNK_SIZE}")
    print(f"Chunk overlap: {config.CHUNK_OVERLAP}")
    print(f"Top K results: {config.TOP_K_RESULTS}")


# Example 6: Batch queries
def example_batch_queries():
    """Run multiple queries"""
    from rag_system import RAGSystem
    
    rag = RAGSystem(use_chroma=True)
    
    if not rag.load_index():
        print("No index found. Please build the index first.")
        return
    
    queries = [
        "ما هي عقوبة الابتزاز الإلكتروني؟",
        "كيف يتم التعامل مع قضايا القتل؟",
        "ما هي إجراءات التحقيق في جرائم النصب؟"
    ]
    
    for query in queries:
        print(f"\nQuery: {query}")
        results = rag.search(query, top_k=2)
        
        for i, (doc, score) in enumerate(results, 1):
            print(f"  Result {i}: {doc.page_content[:100]}... (Score: {score:.4f})")


if __name__ == "__main__":
    print("RAG System Examples")
    print("=" * 60)
    print("\nAvailable examples:")
    print("1. example_build_index() - Build the RAG index")
    print("2. example_search() - Search for documents")
    print("3. example_data_loader() - Use data loader")
    print("4. example_text_chunker() - Use text chunker")
    print("5. example_custom_config() - Custom configuration")
    print("6. example_batch_queries() - Batch queries")
    print("\nTo run an example, import this file and call the function:")
    print("  from examples import example_search")
    print("  example_search()")
    print("=" * 60)

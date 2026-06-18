"""
Simple test script to demonstrate RAG functionality
This creates a minimal working example without requiring large model downloads
"""
import json
import os
from pathlib import Path

# Simple demonstration of data loading
def test_data_loading():
    """Test loading data from various formats"""
    print("=" * 60)
    print("Testing Data Loading")
    print("=" * 60)
    
    data_dirs = [
        "./الجرائم الإلكترونية",
        "./جرايم القتل"
    ]
    
    total_files = 0
    json_files = 0
    txt_files = 0
    
    for data_dir in data_dirs:
        if os.path.exists(data_dir):
            for root, dirs, files in os.walk(data_dir):
                for file in files:
                    total_files += 1
                    ext = Path(file).suffix.lower()
                    
                    if ext == '.json':
                        json_files += 1
                        file_path = os.path.join(root, file)
                        print(f"\nLoading: {file_path}")
                        try:
                            with open(file_path, 'r', encoding='utf-8') as f:
                                data = json.load(f)
                                print(f"  - Type: JSON")
                                print(f"  - Keys: {list(data.keys())[:3]}")
                        except Exception as e:
                            print(f"  - Error: {e}")
                    
                    elif ext == '.txt':
                        txt_files += 1
                        file_path = os.path.join(root, file)
                        print(f"\nLoading: {file_path}")
                        try:
                            with open(file_path, 'r', encoding='utf-8') as f:
                                content = f.read()
                                print(f"  - Type: TXT")
                                print(f"  - Length: {len(content)} characters")
                                print(f"  - Preview: {content[:100]}...")
                        except Exception as e:
                            print(f"  - Error: {e}")
    
    print("\n" + "=" * 60)
    print(f"Total files found: {total_files}")
    print(f"JSON files: {json_files}")
    print(f"TXT files: {txt_files}")
    print("=" * 60)

# Demonstrate text chunking
def test_text_chunking():
    """Test text chunking functionality"""
    print("\n" + "=" * 60)
    print("Testing Text Chunking")
    print("=" * 60)
    
    sample_text = """
    هذا نص تجريبي طويل لاختبار عملية التقسيم. يحتوي هذا النص على عدة جمل.
    سيتم تقسيم هذا النص إلى أجزاء أصغر بناءً على حجم القطعة المحدد.
    كل قطعة ستحتفظ ببعض التداخل مع القطعة التالية لضمان عدم فقدان السياق.
    """ * 5
    
    chunk_size = 200
    chunk_overlap = 50
    
    chunks = []
    start = 0
    
    while start < len(sample_text):
        end = start + chunk_size
        chunk = sample_text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end - chunk_overlap if end < len(sample_text) else end
    
    print(f"\nOriginal text length: {len(sample_text)} characters")
    print(f"Chunk size: {chunk_size}")
    print(f"Chunk overlap: {chunk_overlap}")
    print(f"Number of chunks created: {len(chunks)}")
    
    for i, chunk in enumerate(chunks[:3], 1):
        print(f"\nChunk {i}:")
        print(f"  Length: {len(chunk)}")
        print(f"  Preview: {chunk[:100]}...")
    
    print("=" * 60)

# Demonstrate basic document structure
def test_document_structure():
    """Test document structure"""
    print("\n" + "=" * 60)
    print("Testing Document Structure")
    print("=" * 60)
    
    class SimpleDocument:
        def __init__(self, content, metadata=None):
            self.page_content = content
            self.metadata = metadata or {}
    
    # Load a sample JSON file
    json_file = "./الجرائم الإلكترونية/قضايا انتحال الصفة.json"
    
    if os.path.exists(json_file):
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        documents = []
        
        for key, value in list(data.items())[:2]:
            if isinstance(value, list):
                for item in value[:1]:
                    if isinstance(item, str):
                        doc = SimpleDocument(
                            content=f"{key}: {item}",
                            metadata={"source": json_file, "key": key}
                        )
                        documents.append(doc)
        
        print(f"\nCreated {len(documents)} documents")
        
        for i, doc in enumerate(documents, 1):
            print(f"\nDocument {i}:")
            print(f"  Source: {doc.metadata['source']}")
            print(f"  Key: {doc.metadata['key']}")
            print(f"  Content length: {len(doc.page_content)}")
            print(f"  Content preview: {doc.page_content[:150]}...")
    
    print("\n" + "=" * 60)

# Main test function
def main():
    """Run all tests"""
    print("\n" + "=" * 60)
    print("RAG System Demonstration")
    print("=" * 60)
    
    test_data_loading()
    test_text_chunking()
    test_document_structure()
    
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print("\nThe RAG system includes:")
    print("1. ✓ Data loading from JSON, TXT, and PDF files")
    print("2. ✓ Text chunking with configurable size and overlap")
    print("3. ✓ Document structure with content and metadata")
    print("4. ○ Embeddings generation (requires model download)")
    print("5. ○ Vector store for similarity search (requires embeddings)")
    print("\nTo use the full system with embeddings:")
    print("  1. Install requirements: pip install -r requirements.txt")
    print("  2. Build index: python rag_system.py --build")
    print("  3. Query: python rag_system.py --query 'your query'")
    print("=" * 60)

if __name__ == "__main__":
    main()

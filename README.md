# AI-Powered Criminal Law RAG System

This repository contains a complete Retrieval Augmented Generation (RAG) system for criminal law documents in Arabic. The system processes legal documents about various crimes and enables semantic search using embeddings and vector databases.

## 🌟 Features

- **Multi-Format Data Loading**: Supports JSON, TXT, and PDF file formats
- **Intelligent Text Chunking**: Splits documents into manageable chunks with configurable overlap
- **Multilingual Embeddings**: Uses sentence transformers optimized for Arabic text
- **Flexible Vector Storage**: Supports both ChromaDB and simple pickle-based storage
- **Semantic Search**: Fast similarity search for relevant document retrieval
- **Comprehensive Documentation**: Includes examples and test scripts

## 📊 Data Coverage

The system processes legal documents covering:
- **الجرائم الإلكترونية** (Cybercrimes): Electronic blackmail, identity theft, online fraud, hacking
- **جرايم القتل** (Murder cases): Premeditated murder, manslaughter, abortion cases
- **جرايم السرقه** (Theft cases): Various theft and robbery incidents
- **جرايم المخدرات** (Drug crimes): Drug-related offenses
- **PDF Legal Documents**: Penal codes, constitutions, and international criminal law

**Total**: 70+ documents (43 JSON/TXT files + 3 PDFs)

## 🚀 Quick Start

### 1. Test the System (No Installation Required)

```bash
# Run the test script to verify data loading and chunking
python test_rag.py
```

This will demonstrate:
- Loading documents from all data directories
- Text chunking with overlap
- Document structure and metadata

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

**Note**: This will download ~2GB of models for embeddings. Ensure you have sufficient disk space.

### 3. Build the RAG Index

```bash
# Build with ChromaDB (recommended for production)
python rag_system.py --build

# Or use simple pickle-based storage (for testing)
python rag_system.py --build --use-simple-store
```

This process:
1. Loads all documents (JSON, TXT, PDF)
2. Chunks them into smaller pieces (default: 1000 chars with 200 char overlap)
3. Generates embeddings using multilingual sentence transformers
4. Stores embeddings in a vector database

### 4. Query the System

```bash
# Search for documents about electronic blackmail
python rag_system.py --query "ما هي عقوبة الابتزاز الإلكتروني؟"

# Search for murder cases with more results
python rag_system.py --query "قضايا القتل" --top-k 10

# Search for fraud investigation procedures
python rag_system.py --query "إجراءات التحقيق في النصب"
```

## 📖 Programmatic Usage

### Basic Example

```python
from rag_system import RAGSystem

# Initialize the RAG system
rag = RAGSystem(use_chroma=True)

# Build index (first time only)
rag.build_index()

# Search for relevant documents
query = "ما هي عقوبة الابتزاز الإلكتروني؟"
results = rag.search(query, top_k=5)

# Display results
for doc, score in results:
    print(f"Similarity: {score:.4f}")
    print(f"Content: {doc.page_content[:200]}...")
    print(f"Source: {doc.metadata['source']}")
    print()
```

### More Examples

See `examples.py` for additional usage patterns:
- Custom configuration
- Batch queries
- Using components separately
- Different vector stores

```python
from examples import example_search, example_batch_queries

# Run a search example
example_search()

# Run batch queries
example_batch_queries()
```

## ⚙️ Configuration

Edit `config.py` to customize:

```python
# Chunking parameters
CHUNK_SIZE = 1000          # Characters per chunk
CHUNK_OVERLAP = 200        # Overlap between chunks

# Embedding model (supports Arabic)
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"

# Vector store
VECTOR_STORE_TYPE = "chroma"
VECTOR_STORE_PATH = "./vector_store"

# Search results
TOP_K_RESULTS = 5          # Number of results to return
```

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    RAG System Pipeline                   │
├─────────────────────────────────────────────────────────┤
│                                                          │
│  1. Data Loader (data_loader.py)                        │
│     ├── Load JSON files                                 │
│     ├── Load TXT files                                  │
│     └── Load PDF files                                  │
│                                                          │
│  2. Text Chunker (text_chunker.py)                      │
│     └── Split documents with overlap                    │
│                                                          │
│  3. Embedding Generator (embeddings.py)                 │
│     └── Generate multilingual embeddings                │
│                                                          │
│  4. Vector Store (embeddings.py)                        │
│     ├── ChromaDB (recommended)                          │
│     └── Simple pickle store (fallback)                  │
│                                                          │
│  5. Search & Retrieval (rag_system.py)                  │
│     └── Cosine similarity search                        │
│                                                          │
└─────────────────────────────────────────────────────────┘
```

## 📋 Requirements

- **Python**: 3.8 or higher
- **Disk Space**: ~2GB for embedding models
- **Memory**: 4GB+ RAM recommended

### Dependencies

- `sentence-transformers`: Multilingual embeddings
- `chromadb`: Vector database
- `pypdf2` / `pdfplumber`: PDF processing
- `transformers`: Transformer models
- `numpy`: Numerical operations
- `tqdm`: Progress bars

See `requirements.txt` for specific versions.

## 🧪 Testing

```bash
# Run the test script
python test_rag.py

# Expected output:
# - Successfully loads 43 JSON/TXT files
# - Demonstrates text chunking
# - Shows document structure
```

## 📝 File Structure

```
.
├── config.py              # Configuration settings
├── data_loader.py         # Document loading from multiple formats
├── text_chunker.py        # Text chunking with overlap
├── embeddings.py          # Embedding generation and vector store
├── rag_system.py          # Main RAG orchestration
├── examples.py            # Usage examples
├── test_rag.py            # Test script (no dependencies)
├── requirements.txt       # Python dependencies
├── README.md              # This file
├── .gitignore             # Git ignore rules
│
├── الجرائم الإلكترونية/   # Cybercrime documents
├── جرايم القتل/           # Murder case documents
├── جرايم السرقه/          # Theft case documents
├── جرايم المخدرات/        # Drug crime documents
└── *.pdf                  # Legal code PDFs
```

## 🔍 How It Works

1. **Data Loading**: The system recursively scans configured directories and loads documents from JSON, TXT, and PDF files, preserving metadata.

2. **Chunking**: Documents are split into overlapping chunks to maintain context while keeping chunk sizes manageable for embedding generation.

3. **Embedding**: Each chunk is converted into a dense vector representation using a multilingual sentence transformer model that understands Arabic.

4. **Indexing**: Embeddings are stored in a vector database (ChromaDB or pickle file) for fast retrieval.

5. **Retrieval**: When querying, the system:
   - Converts the query to an embedding
   - Finds the most similar document chunks using cosine similarity
   - Returns ranked results with similarity scores

## 🤝 Contributing

This is a specialized RAG system for criminal law documents. Contributions are welcome for:
- Additional data sources
- Improved chunking strategies
- Better embedding models for Arabic legal text
- Enhanced retrieval mechanisms

## 📄 License

See repository license file for details.

## 🙏 Acknowledgments

- Built using open-source libraries: sentence-transformers, ChromaDB, LangChain ecosystem
- Arabic language support via multilingual models
- Criminal law data from Egyptian legal sources

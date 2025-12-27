# AI-Powered Criminal Law RAG System

This repository contains a Retrieval Augmented Generation (RAG) system for criminal law documents in Arabic.

## Features

- **Data Loading**: Supports JSON, TXT, and PDF file formats
- **Text Chunking**: Intelligently splits documents into manageable chunks with overlap
- **Embeddings**: Uses multilingual sentence transformers for Arabic text
- **Vector Store**: Supports both ChromaDB and simple pickle-based storage
- **Search**: Fast similarity search for document retrieval

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Build the RAG index:
```bash
python rag_system.py --build
```

This will:
- Load all documents from the data directories
- Chunk them into smaller pieces
- Generate embeddings for each chunk
- Store them in a vector database

## Usage

### Building the Index

```bash
# Build with ChromaDB (recommended)
python rag_system.py --build

# Build with simple vector store
python rag_system.py --build --use-simple-store
```

### Querying the System

```bash
# Search for documents
python rag_system.py --query "ما هي عقوبة الابتزاز الإلكتروني؟"

# Get more results
python rag_system.py --query "قضايا القتل" --top-k 10
```

## Configuration

Edit `config.py` to customize:
- Chunk size and overlap
- Embedding model
- Vector store location
- Data directories
- Number of search results

## Data Structure

The system processes data from:
- `الجرائم الإلكترونية/` - Cybercrimes
- `جرايم القتل/` - Murder cases
- `جرايم السرقه/` - Theft cases
- `جرايم المخدرات/` - Drug-related crimes
- PDF documents (legal codes and constitutions)

## Architecture

The RAG system consists of:

1. **Data Loader** (`data_loader.py`): Loads documents from various formats
2. **Text Chunker** (`text_chunker.py`): Splits documents into chunks
3. **Embeddings** (`embeddings.py`): Generates and manages embeddings
4. **RAG System** (`rag_system.py`): Orchestrates the entire pipeline

## Example

```python
from rag_system import RAGSystem

# Initialize
rag = RAGSystem()

# Build index (first time only)
rag.build_index()

# Search
results = rag.search("ما هي عقوبة الابتزاز الإلكتروني؟", top_k=5)

for doc, score in results:
    print(f"Score: {score}")
    print(f"Content: {doc.page_content}")
    print(f"Source: {doc.metadata['source']}")
```

## Requirements

- Python 3.8+
- See `requirements.txt` for full list of dependencies

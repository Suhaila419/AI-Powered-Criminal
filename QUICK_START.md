# Quick Reference Guide

## Command Line Usage

### Build the Index
```bash
# Using ChromaDB (recommended)
python rag_system.py --build

# Using simple store
python rag_system.py --build --use-simple-store
```

### Query the System
```bash
# Basic query
python rag_system.py --query "ما هي عقوبة الابتزاز الإلكتروني؟"

# Get more results
python rag_system.py --query "قضايا القتل" --top-k 10
```

## Python API

### Complete Workflow
```python
from rag_system import RAGSystem

# Initialize
rag = RAGSystem(use_chroma=True)

# Build index (first time)
rag.build_index()

# Search
results = rag.search("ما هي عقوبة الابتزاز الإلكتروني؟", top_k=5)

for doc, score in results:
    print(f"Score: {score:.4f}")
    print(f"Content: {doc.page_content}")
    print(f"Source: {doc.metadata['source']}")
```

### Load Existing Index
```python
from rag_system import RAGSystem

rag = RAGSystem(use_chroma=True)

# Load existing index
if rag.load_index():
    results = rag.search("قضايا الابتزاز", top_k=3)
else:
    print("No index found. Run: rag.build_index()")
```

### Use Components Separately

#### Data Loader Only
```python
from data_loader import DataLoader
import config

loader = DataLoader(config.DATA_DIRS, config.PDF_FILES)
documents = loader.load_all_documents()
print(f"Loaded {len(documents)} documents")
```

#### Text Chunker Only
```python
from text_chunker import TextChunker
from data_loader import Document

chunker = TextChunker(chunk_size=1000, chunk_overlap=200)

doc = Document(content="Your long text here...", metadata={})
chunks = chunker.chunk_documents([doc])

print(f"Created {len(chunks)} chunks")
```

## Common Queries

### Cybercrimes
```bash
python rag_system.py --query "الابتزاز الإلكتروني"
python rag_system.py --query "اختراق الحسابات"
python rag_system.py --query "النصب والاحتيال عبر الإنترنت"
python rag_system.py --query "انتحال الصفة"
```

### Murder Cases
```bash
python rag_system.py --query "القتل العمد"
python rag_system.py --query "الضرب المفضي إلى الموت"
python rag_system.py --query "قتل الخطأ"
```

### Investigation Procedures
```bash
python rag_system.py --query "إجراءات التحقيق"
python rag_system.py --query "دور النيابة العامة"
python rag_system.py --query "جمع الأدلة"
```

## Configuration

Edit `config.py`:

```python
# Adjust chunk size for different granularity
CHUNK_SIZE = 1000          # Smaller = more precise, larger = more context
CHUNK_OVERLAP = 200        # Higher = more context preservation

# Change results count
TOP_K_RESULTS = 5          # More results = broader coverage

# Use different embedding model
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
```

## Troubleshooting

### Issue: No space left on device
```bash
# Use simple store instead of ChromaDB
python rag_system.py --build --use-simple-store
```

### Issue: Model download fails
```bash
# Pre-download models
pip install sentence-transformers
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('paraphrase-multilingual-mpnet-base-v2')"
```

### Issue: PDF loading fails
```bash
# Install PDF dependencies
pip install pypdf2 pdfplumber
```

## Performance Tips

1. **Use ChromaDB** for production (faster queries)
2. **Adjust chunk size** based on your use case:
   - Legal definitions: 500-800 chars
   - Case descriptions: 1000-1500 chars
   - Full documents: 2000+ chars
3. **Batch queries** for better performance
4. **Cache results** for repeated queries

## Testing

```bash
# Test without dependencies
python test_rag.py

# Test with full system
python rag_system.py --build
python rag_system.py --query "test"
```

## File Structure
```
config.py           → Configuration
data_loader.py      → Load JSON/TXT/PDF
text_chunker.py     → Chunk text
embeddings.py       → Generate embeddings
rag_system.py       → Main orchestrator
examples.py         → Usage examples
test_rag.py         → Test script
```

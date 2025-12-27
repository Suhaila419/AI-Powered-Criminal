"""
Configuration file for RAG system
"""
import os

# Chunking parameters
CHUNK_SIZE = 1000  # Characters per chunk
CHUNK_OVERLAP = 200  # Overlap between chunks

# Embedding model
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"  # Supports Arabic

# Vector store settings
VECTOR_STORE_TYPE = "chroma"  # Options: "chroma", "faiss"
VECTOR_STORE_PATH = "./vector_store"

# Data directories
DATA_DIRS = [
    "./الجرائم الإلكترونية",
    "./جرايم القتل",
    "./جرايم السرقه",
    "./جرايم المخدرات"
]

# PDF files
PDF_FILES = [
    "./Palestine-Penal-Code-Gaza-Egyptian-1939-Arabic.pdf",
    "./القانون الجنائي الدولي .pdf",
    "./دستور-جمهورية-مصر-العربية-2019.pdf"
]

# Supported file extensions
SUPPORTED_EXTENSIONS = [".json", ".txt", ".pdf"]

# Retrieval settings
TOP_K_RESULTS = 5  # Number of documents to retrieve

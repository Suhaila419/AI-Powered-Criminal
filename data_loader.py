"""
Data loader module for loading documents from various file formats
"""
import os
import json
from typing import List, Dict
from pathlib import Path
try:
    import PyPDF2
except ImportError:
    PyPDF2 = None
try:
    import pdfplumber
except ImportError:
    pdfplumber = None


class Document:
    """Simple document class to store text and metadata"""
    def __init__(self, content: str, metadata: Dict = None):
        self.page_content = content
        self.metadata = metadata or {}


class DataLoader:
    """Loads documents from JSON, TXT, and PDF files"""
    
    def __init__(self, data_dirs: List[str], pdf_files: List[str] = None):
        self.data_dirs = data_dirs
        self.pdf_files = pdf_files or []
        
    def load_json_file(self, file_path: str) -> List[Document]:
        """Load and parse JSON files"""
        documents = []
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
            # Handle different JSON structures
            if isinstance(data, dict):
                for key, value in data.items():
                    if isinstance(value, list):
                        for item in value:
                            if isinstance(item, str):
                                documents.append(Document(
                                    content=f"{key}: {item}",
                                    metadata={"source": file_path, "key": key}
                                ))
                    elif isinstance(value, str):
                        documents.append(Document(
                            content=f"{key}: {value}",
                            metadata={"source": file_path, "key": key}
                        ))
            elif isinstance(data, list):
                for item in data:
                    if isinstance(item, str):
                        documents.append(Document(
                            content=item,
                            metadata={"source": file_path}
                        ))
                        
        except Exception as e:
            print(f"Error loading JSON file {file_path}: {e}")
            
        return documents
    
    def load_txt_file(self, file_path: str) -> List[Document]:
        """Load text files"""
        documents = []
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
                
            if content.strip():
                documents.append(Document(
                    content=content,
                    metadata={"source": file_path}
                ))
                
        except Exception as e:
            print(f"Error loading TXT file {file_path}: {e}")
            
        return documents
    
    def load_pdf_file(self, file_path: str) -> List[Document]:
        """Load PDF files"""
        documents = []
        
        if pdfplumber is None and PyPDF2 is None:
            print(f"Warning: PDF libraries not installed. Skipping {file_path}")
            print("Install with: pip install pypdf2 pdfplumber")
            return documents
        
        # Try pdfplumber first
        if pdfplumber is not None:
            try:
                with pdfplumber.open(file_path) as pdf:
                    for page_num, page in enumerate(pdf.pages):
                        text = page.extract_text()
                        if text and text.strip():
                            documents.append(Document(
                                content=text,
                                metadata={
                                    "source": file_path,
                                    "page": page_num + 1
                                }
                            ))
                return documents
            except Exception as e:
                print(f"Error loading PDF with pdfplumber {file_path}: {e}")
        
        # Fallback to PyPDF2
        if PyPDF2 is not None:
            try:
                with open(file_path, 'rb') as f:
                    pdf_reader = PyPDF2.PdfReader(f)
                    for page_num, page in enumerate(pdf_reader.pages):
                        text = page.extract_text()
                        if text and text.strip():
                            documents.append(Document(
                                content=text,
                                metadata={
                                    "source": file_path,
                                    "page": page_num + 1
                                }
                            ))
            except Exception as e:
                print(f"Error loading PDF with PyPDF2 {file_path}: {e}")
        
        return documents
    
    def load_all_documents(self) -> List[Document]:
        """Load all documents from configured directories and files"""
        all_documents = []
        
        # Load from directories
        for data_dir in self.data_dirs:
            if not os.path.exists(data_dir):
                print(f"Warning: Directory {data_dir} does not exist")
                continue
                
            for root, dirs, files in os.walk(data_dir):
                for file in files:
                    file_path = os.path.join(root, file)
                    ext = Path(file).suffix.lower()
                    
                    if ext == '.json':
                        docs = self.load_json_file(file_path)
                        all_documents.extend(docs)
                        print(f"Loaded {len(docs)} documents from {file_path}")
                    elif ext == '.txt':
                        docs = self.load_txt_file(file_path)
                        all_documents.extend(docs)
                        print(f"Loaded {len(docs)} documents from {file_path}")
        
        # Load PDF files
        for pdf_file in self.pdf_files:
            if os.path.exists(pdf_file):
                docs = self.load_pdf_file(pdf_file)
                all_documents.extend(docs)
                print(f"Loaded {len(docs)} documents from {pdf_file}")
            else:
                print(f"Warning: PDF file {pdf_file} does not exist")
        
        print(f"\nTotal documents loaded: {len(all_documents)}")
        return all_documents

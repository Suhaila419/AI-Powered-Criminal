"""
Text chunking module for splitting documents into manageable chunks
"""
from typing import List
from data_loader import Document


class TextChunker:
    """Splits documents into smaller chunks with overlap"""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
    def split_text(self, text: str) -> List[str]:
        """Split text into chunks with overlap"""
        if len(text) <= self.chunk_size:
            return [text]
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + self.chunk_size
            
            # If this is not the last chunk, try to break at a sentence or word boundary
            if end < len(text):
                # Look for sentence boundaries
                # Arabic: . (U+002E), ؟ (U+061F), ؛ (U+061B), ، (U+060C)
                # English: . ! ?
                sentence_breaks = ['.', '!', '?', '؟', '؛', '،']
                last_break = -1
                
                # Search backward from end position, but not beyond the overlap region
                search_start = max(start, end - self.chunk_overlap)
                for i in range(end - 1, search_start, -1):
                    if text[i] in sentence_breaks:
                        last_break = i + 1
                        break
                
                # If no sentence break found, look for space
                if last_break == -1:
                    for i in range(end - 1, search_start, -1):
                        if text[i].isspace():
                            last_break = i
                            break
                
                if last_break != -1:
                    end = last_break
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            # Move start position considering overlap
            start = end - self.chunk_overlap if end < len(text) else end
            
        return chunks
    
    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """Chunk a list of documents"""
        chunked_documents = []
        
        for doc in documents:
            chunks = self.split_text(doc.page_content)
            
            for i, chunk in enumerate(chunks):
                # Create new document for each chunk with metadata
                chunk_metadata = doc.metadata.copy()
                chunk_metadata['chunk_id'] = i
                chunk_metadata['total_chunks'] = len(chunks)
                
                chunked_documents.append(Document(
                    content=chunk,
                    metadata=chunk_metadata
                ))
        
        return chunked_documents

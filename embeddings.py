"""
Embedding generation and vector store management
"""
import os
import pickle
from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer
from data_loader import Document


class EmbeddingGenerator:
    """Generate embeddings for documents using sentence transformers"""
    
    def __init__(self, model_name: str = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"):
        print(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        print("Embedding model loaded successfully")
        
    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for a list of texts"""
        print(f"Generating embeddings for {len(texts)} texts...")
        embeddings = self.model.encode(texts, show_progress_bar=True)
        return embeddings


class VectorStore:
    """Simple vector store for storing and retrieving document embeddings"""
    
    def __init__(self, store_path: str = "./vector_store"):
        self.store_path = store_path
        self.documents = []
        self.embeddings = None
        
        # Create store directory if it doesn't exist
        os.makedirs(store_path, exist_ok=True)
        
    def add_documents(self, documents: List[Document], embeddings: np.ndarray):
        """Add documents and their embeddings to the store"""
        self.documents = documents
        self.embeddings = embeddings
        print(f"Added {len(documents)} documents to vector store")
        
    def save(self):
        """Save the vector store to disk"""
        store_file = os.path.join(self.store_path, "vector_store.pkl")
        
        data = {
            'documents': self.documents,
            'embeddings': self.embeddings
        }
        
        with open(store_file, 'wb') as f:
            pickle.dump(data, f)
        
        print(f"Vector store saved to {store_file}")
        
    def load(self):
        """Load the vector store from disk"""
        store_file = os.path.join(self.store_path, "vector_store.pkl")
        
        if not os.path.exists(store_file):
            print(f"No existing vector store found at {store_file}")
            return False
        
        with open(store_file, 'rb') as f:
            data = pickle.load(f)
        
        self.documents = data['documents']
        self.embeddings = data['embeddings']
        
        print(f"Vector store loaded from {store_file}")
        print(f"Loaded {len(self.documents)} documents")
        return True
    
    def similarity_search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[tuple]:
        """Search for similar documents using cosine similarity"""
        if self.embeddings is None or len(self.documents) == 0:
            print("Vector store is empty")
            return []
        
        # Calculate cosine similarity
        query_norm = query_embedding / np.linalg.norm(query_embedding)
        embeddings_norm = self.embeddings / np.linalg.norm(self.embeddings, axis=1, keepdims=True)
        
        similarities = np.dot(embeddings_norm, query_norm)
        
        # Get top k indices
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        # Return documents with their similarity scores
        results = []
        for idx in top_indices:
            results.append((self.documents[idx], float(similarities[idx])))
        
        return results


class ChromaVectorStore:
    """Vector store using ChromaDB"""
    
    def __init__(self, store_path: str = "./vector_store"):
        try:
            import chromadb
            from chromadb.config import Settings
            
            self.store_path = store_path
            os.makedirs(store_path, exist_ok=True)
            
            self.client = chromadb.PersistentClient(
                path=store_path,
                settings=Settings(anonymized_telemetry=False)
            )
            
            # Create or get collection
            self.collection = self.client.get_or_create_collection(
                name="criminal_law_documents",
                metadata={"description": "Criminal law cases and documents"}
            )
            
            print(f"ChromaDB initialized at {store_path}")
            
        except ImportError:
            raise ImportError("ChromaDB not installed. Install with: pip install chromadb")
    
    def add_documents(self, documents: List[Document], embeddings: np.ndarray):
        """Add documents and embeddings to ChromaDB"""
        # Prepare data for ChromaDB
        ids = [f"doc_{i}" for i in range(len(documents))]
        texts = [doc.page_content for doc in documents]
        metadatas = [doc.metadata for doc in documents]
        embeddings_list = embeddings.tolist()
        
        # Add to collection in batches
        batch_size = 100
        for i in range(0, len(documents), batch_size):
            end_idx = min(i + batch_size, len(documents))
            
            self.collection.add(
                ids=ids[i:end_idx],
                documents=texts[i:end_idx],
                metadatas=metadatas[i:end_idx],
                embeddings=embeddings_list[i:end_idx]
            )
        
        print(f"Added {len(documents)} documents to ChromaDB")
    
    def similarity_search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[tuple]:
        """Search for similar documents"""
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k
        )
        
        # Convert results to list of (Document, score) tuples
        search_results = []
        
        if results['documents'] and len(results['documents']) > 0:
            for i in range(len(results['documents'][0])):
                doc = Document(
                    content=results['documents'][0][i],
                    metadata=results['metadatas'][0][i] if results['metadatas'] else {}
                )
                distance = results['distances'][0][i] if results['distances'] else 0
                # Convert distance to similarity score
                # ChromaDB typically uses L2 (Euclidean) distance by default
                # Transform to similarity in [0,1] range where 1 is most similar
                # Using 1/(1+d) ensures: d=0 -> similarity=1, larger d -> smaller similarity
                similarity = 1.0 / (1.0 + distance)
                search_results.append((doc, similarity))
        
        return search_results
    
    def get_count(self) -> int:
        """Get the number of documents in the store"""
        return self.collection.count()

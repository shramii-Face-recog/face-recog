"""
Vector Database Module for Fast Face Similarity Search
Supports FAISS, Annoy, and in-memory search
"""
import os
import pickle
import numpy as np
from typing import List, Dict, Optional, Tuple
import logging
from abc import ABC, abstractmethod
from config import config, VectorDatabaseType
import json

# FAISS import with fallback
try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False

# Annoy import with fallback
try:
    from annoy import AnnoyIndex
    ANNOY_AVAILABLE = True
except ImportError:
    ANNOY_AVAILABLE = False

logger = logging.getLogger(__name__)

class VectorDatabase(ABC):
    """Abstract base class for vector databases"""
    
    @abstractmethod
    def add_vectors(self, vectors: List[np.ndarray], ids: List[str], metadata: List[Dict] = None):
        """Add vectors to the database"""
        pass
    
    @abstractmethod
    def search(self, query_vector: np.ndarray, k: int = 10) -> List[Tuple[str, float, Dict]]:
        """Search for similar vectors"""
        pass
    
    @abstractmethod
    def remove_vector(self, vector_id: str) -> bool:
        """Remove a vector from the database"""
        pass
    
    @abstractmethod
    def save(self, path: str):
        """Save the database to disk"""
        pass
    
    @abstractmethod
    def load(self, path: str):
        """Load the database from disk"""
        pass
    
    @abstractmethod
    def get_size(self) -> int:
        """Get the number of vectors in the database"""
        pass

class FAISSVectorDatabase(VectorDatabase):
    """FAISS-based vector database for high-performance similarity search"""
    
    def __init__(self, dimension: int, index_type: str = "IndexFlatIP"):
        if not FAISS_AVAILABLE:
            raise ImportError("FAISS not available. Install with: pip install faiss-cpu")
        
        self.dimension = dimension
        self.index_type = index_type
        self.index = None
        self.id_to_index = {}  # Map from string ID to index position
        self.index_to_id = {}  # Map from index position to string ID
        self.metadata = {}     # Metadata for each ID
        self.next_index = 0
        
        self._create_index()
    
    def _create_index(self):
        """Create FAISS index"""
        if self.index_type == "IndexFlatIP":
            # Inner product (good for normalized vectors)
            self.index = faiss.IndexFlatIP(self.dimension)
        elif self.index_type == "IndexFlatL2":
            # L2 distance
            self.index = faiss.IndexFlatL2(self.dimension)
        elif self.index_type == "IndexIVFFlat":
            # Inverted file index for faster search on large datasets
            quantizer = faiss.IndexFlatL2(self.dimension)
            self.index = faiss.IndexIVFFlat(quantizer, self.dimension, min(100, max(1, int(np.sqrt(10000)))))
        else:
            # Default to flat IP
            self.index = faiss.IndexFlatIP(self.dimension)
    
    def add_vectors(self, vectors: List[np.ndarray], ids: List[str], metadata: List[Dict] = None):
        """Add vectors to FAISS index"""
        if len(vectors) != len(ids):
            raise ValueError("Number of vectors must match number of IDs")
        
        if metadata is None:
            metadata = [{}] * len(vectors)
        
        # Convert to numpy array
        vector_array = np.array(vectors).astype(np.float32)
        
        # Normalize vectors for cosine similarity
        faiss.normalize_L2(vector_array)
        
        # Add to index
        start_idx = self.next_index
        self.index.add(vector_array)
        
        # Update mappings
        for i, (vector_id, meta) in enumerate(zip(ids, metadata)):
            index_pos = start_idx + i
            self.id_to_index[vector_id] = index_pos
            self.index_to_id[index_pos] = vector_id
            self.metadata[vector_id] = meta
        
        self.next_index += len(vectors)
        
        # Train index if needed
        if hasattr(self.index, 'is_trained') and not self.index.is_trained:
            if self.index.ntotal >= self.index.nlist:
                self.index.train(vector_array)
    
    def search(self, query_vector: np.ndarray, k: int = 10) -> List[Tuple[str, float, Dict]]:
        """Search for similar vectors"""
        if self.index.ntotal == 0:
            return []
        
        # Normalize query vector
        query_vector = query_vector.astype(np.float32).reshape(1, -1)
        faiss.normalize_L2(query_vector)
        
        # Search
        similarities, indices = self.index.search(query_vector, min(k, self.index.ntotal))
        
        results = []
        for similarity, index_pos in zip(similarities[0], indices[0]):
            if index_pos == -1:  # FAISS returns -1 for empty slots
                continue
            
            vector_id = self.index_to_id.get(index_pos)
            if vector_id:
                metadata = self.metadata.get(vector_id, {})
                # Convert inner product to similarity score
                similarity_score = float(similarity)
                results.append((vector_id, similarity_score, metadata))
        
        return results
    
    def remove_vector(self, vector_id: str) -> bool:
        """Remove a vector (mark as inactive)"""
        if vector_id in self.id_to_index:
            # FAISS doesn't support direct removal, so we mark as inactive
            self.metadata[vector_id]['active'] = False
            return True
        return False
    
    def save(self, path: str):
        """Save FAISS index and metadata"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        # Save FAISS index
        faiss.write_index(self.index, f"{path}.faiss")
        
        # Save metadata
        with open(f"{path}.meta", 'wb') as f:
            pickle.dump({
                'id_to_index': self.id_to_index,
                'index_to_id': self.index_to_id,
                'metadata': self.metadata,
                'next_index': self.next_index,
                'dimension': self.dimension,
                'index_type': self.index_type
            }, f)
    
    def load(self, path: str):
        """Load FAISS index and metadata"""
        try:
            # Load FAISS index
            self.index = faiss.read_index(f"{path}.faiss")
            
            # Load metadata
            with open(f"{path}.meta", 'rb') as f:
                data = pickle.load(f)
                self.id_to_index = data['id_to_index']
                self.index_to_id = data['index_to_id']
                self.metadata = data['metadata']
                self.next_index = data['next_index']
                self.dimension = data['dimension']
                self.index_type = data['index_type']
            
            return True
        except Exception as e:
            logger.error(f"Error loading FAISS index: {str(e)}")
            return False
    
    def get_size(self) -> int:
        """Get number of vectors in index"""
        return self.index.ntotal if self.index else 0

class AnnoyVectorDatabase(VectorDatabase):
    """Annoy-based vector database"""
    
    def __init__(self, dimension: int, metric: str = "angular"):
        if not ANNOY_AVAILABLE:
            raise ImportError("Annoy not available. Install with: pip install annoy")
        
        self.dimension = dimension
        self.metric = metric  # 'angular', 'euclidean', 'manhattan', 'hamming', 'dot'
        self.index = AnnoyIndex(dimension, metric)
        self.id_to_index = {}
        self.index_to_id = {}
        self.metadata = {}
        self.next_index = 0
        self.built = False
    
    def add_vectors(self, vectors: List[np.ndarray], ids: List[str], metadata: List[Dict] = None):
        """Add vectors to Annoy index"""
        if self.built:
            raise RuntimeError("Cannot add vectors to built Annoy index. Create a new index.")
        
        if len(vectors) != len(ids):
            raise ValueError("Number of vectors must match number of IDs")
        
        if metadata is None:
            metadata = [{}] * len(vectors)
        
        for vector, vector_id, meta in zip(vectors, ids, metadata):
            self.index.add_item(self.next_index, vector.astype(np.float32))
            self.id_to_index[vector_id] = self.next_index
            self.index_to_id[self.next_index] = vector_id
            self.metadata[vector_id] = meta
            self.next_index += 1
    
    def build(self, n_trees: int = 10):
        """Build the Annoy index"""
        self.index.build(n_trees)
        self.built = True
    
    def search(self, query_vector: np.ndarray, k: int = 10) -> List[Tuple[str, float, Dict]]:
        """Search for similar vectors"""
        if not self.built:
            # Auto-build if not built
            self.build()
        
        if self.next_index == 0:
            return []
        
        # Search
        indices, distances = self.index.get_nns_by_vector(
            query_vector.astype(np.float32), 
            min(k, self.next_index), 
            include_distances=True
        )
        
        results = []
        for index_pos, distance in zip(indices, distances):
            vector_id = self.index_to_id.get(index_pos)
            if vector_id:
                metadata = self.metadata.get(vector_id, {})
                # Convert distance to similarity (for angular distance)
                if self.metric == "angular":
                    similarity = 1.0 - (distance / np.pi)
                else:
                    similarity = 1.0 / (1.0 + distance)
                results.append((vector_id, float(similarity), metadata))
        
        return results
    
    def remove_vector(self, vector_id: str) -> bool:
        """Remove a vector (mark as inactive)"""
        if vector_id in self.id_to_index:
            self.metadata[vector_id]['active'] = False
            return True
        return False
    
    def save(self, path: str):
        """Save Annoy index and metadata"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        if not self.built:
            self.build()
        
        # Save Annoy index
        self.index.save(f"{path}.annoy")
        
        # Save metadata
        with open(f"{path}.meta", 'wb') as f:
            pickle.dump({
                'id_to_index': self.id_to_index,
                'index_to_id': self.index_to_id,
                'metadata': self.metadata,
                'next_index': self.next_index,
                'dimension': self.dimension,
                'metric': self.metric
            }, f)
    
    def load(self, path: str):
        """Load Annoy index and metadata"""
        try:
            # Load Annoy index
            self.index = AnnoyIndex(self.dimension, self.metric)
            self.index.load(f"{path}.annoy")
            self.built = True
            
            # Load metadata
            with open(f"{path}.meta", 'rb') as f:
                data = pickle.load(f)
                self.id_to_index = data['id_to_index']
                self.index_to_id = data['index_to_id']
                self.metadata = data['metadata']
                self.next_index = data['next_index']
                self.dimension = data['dimension']
                self.metric = data['metric']
            
            return True
        except Exception as e:
            logger.error(f"Error loading Annoy index: {str(e)}")
            return False
    
    def get_size(self) -> int:
        """Get number of vectors in index"""
        return self.next_index

class InMemoryVectorDatabase(VectorDatabase):
    """Simple in-memory vector database for small datasets"""
    
    def __init__(self, dimension: int):
        self.dimension = dimension
        self.vectors = {}
        self.metadata = {}
    
    def add_vectors(self, vectors: List[np.ndarray], ids: List[str], metadata: List[Dict] = None):
        """Add vectors to memory"""
        if len(vectors) != len(ids):
            raise ValueError("Number of vectors must match number of IDs")
        
        if metadata is None:
            metadata = [{}] * len(vectors)
        
        for vector, vector_id, meta in zip(vectors, ids, metadata):
            self.vectors[vector_id] = vector.astype(np.float32)
            self.metadata[vector_id] = meta
    
    def search(self, query_vector: np.ndarray, k: int = 10) -> List[Tuple[str, float, Dict]]:
        """Search using brute force"""
        if not self.vectors:
            return []
        
        results = []
        query_vector = query_vector.astype(np.float32)
        
        for vector_id, vector in self.vectors.items():
            # Skip inactive vectors
            if not self.metadata[vector_id].get('active', True):
                continue
            
            # Calculate cosine similarity
            similarity = np.dot(query_vector, vector) / (np.linalg.norm(query_vector) * np.linalg.norm(vector))
            similarity = float(similarity)
            
            metadata = self.metadata[vector_id]
            results.append((vector_id, similarity, metadata))
        
        # Sort by similarity (descending)
        results.sort(key=lambda x: x[1], reverse=True)
        
        return results[:k]
    
    def remove_vector(self, vector_id: str) -> bool:
        """Remove a vector"""
        if vector_id in self.vectors:
            del self.vectors[vector_id]
            if vector_id in self.metadata:
                del self.metadata[vector_id]
            return True
        return False
    
    def save(self, path: str):
        """Save to disk"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        with open(f"{path}.pkl", 'wb') as f:
            pickle.dump({
                'vectors': self.vectors,
                'metadata': self.metadata,
                'dimension': self.dimension
            }, f)
    
    def load(self, path: str):
        """Load from disk"""
        try:
            with open(f"{path}.pkl", 'rb') as f:
                data = pickle.load(f)
                self.vectors = data['vectors']
                self.metadata = data['metadata']
                self.dimension = data['dimension']
            return True
        except Exception as e:
            logger.error(f"Error loading in-memory database: {str(e)}")
            return False
    
    def get_size(self) -> int:
        """Get number of vectors"""
        return len(self.vectors)

class VectorDatabaseManager:
    """Manager for vector databases"""
    
    def __init__(self):
        self.database = None
        self.db_type = config.database.vector_db_type
        self.dimension = config.database.vector_dimension
        self.db_path = config.database.vector_db_path
        
        self._initialize_database()
    
    def _initialize_database(self):
        """Initialize the vector database"""
        try:
            if self.db_type == VectorDatabaseType.FAISS:
                if FAISS_AVAILABLE:
                    self.database = FAISSVectorDatabase(
                        dimension=self.dimension,
                        index_type=config.database.faiss_index_type
                    )
                    logger.info("Initialized FAISS vector database")
                else:
                    logger.warning("FAISS not available, falling back to in-memory")
                    self.database = InMemoryVectorDatabase(self.dimension)
            
            elif self.db_type == VectorDatabaseType.ANNOY:
                if ANNOY_AVAILABLE:
                    self.database = AnnoyVectorDatabase(
                        dimension=self.dimension,
                        metric="angular"
                    )
                    logger.info("Initialized Annoy vector database")
                else:
                    logger.warning("Annoy not available, falling back to in-memory")
                    self.database = InMemoryVectorDatabase(self.dimension)
            
            else:
                self.database = InMemoryVectorDatabase(self.dimension)
                logger.info("Initialized in-memory vector database")
            
            # Try to load existing database
            if os.path.exists(f"{self.db_path}.faiss") or os.path.exists(f"{self.db_path}.annoy") or os.path.exists(f"{self.db_path}.pkl"):
                success = self.database.load(self.db_path)
                if success:
                    logger.info(f"Loaded existing vector database with {self.database.get_size()} vectors")
                else:
                    logger.warning("Failed to load existing database, starting fresh")
            
        except Exception as e:
            logger.error(f"Error initializing vector database: {str(e)}")
            # Fallback to in-memory
            self.database = InMemoryVectorDatabase(self.dimension)
    
    def add_face_encoding(self, employee_id: str, encoding: np.ndarray, metadata: Dict = None):
        """Add a face encoding to the database"""
        if metadata is None:
            metadata = {'active': True}
        
        self.database.add_vectors([encoding], [employee_id], [metadata])
        
        # Auto-save periodically
        if self.database.get_size() % 10 == 0:  # Save every 10 additions
            self.save_database()
    
    def search_similar_faces(self, query_encoding: np.ndarray, k: int = 5, min_similarity: float = 0.5) -> List[Tuple[str, float, Dict]]:
        """Search for similar faces"""
        results = self.database.search(query_encoding, k)
        
        # Filter by minimum similarity and active status
        filtered_results = [
            (employee_id, similarity, metadata)
            for employee_id, similarity, metadata in results
            if similarity >= min_similarity and metadata.get('active', True)
        ]
        
        return filtered_results
    
    def remove_face_encoding(self, employee_id: str) -> bool:
        """Remove a face encoding"""
        return self.database.remove_vector(employee_id)
    
    def save_database(self):
        """Save the database to disk"""
        try:
            self.database.save(self.db_path)
            logger.info("Vector database saved successfully")
        except Exception as e:
            logger.error(f"Error saving vector database: {str(e)}")
    
    def get_database_stats(self) -> Dict:
        """Get database statistics"""
        return {
            'type': self.db_type.value,
            'dimension': self.dimension,
            'total_vectors': self.database.get_size(),
            'active_vectors': len([
                v for v in self.database.metadata.values()
                if v.get('active', True)
            ]) if hasattr(self.database, 'metadata') else self.database.get_size()
        }
    
    def rebuild_database(self):
        """Rebuild the database (useful for Annoy after adding vectors)"""
        if isinstance(self.database, AnnoyVectorDatabase):
            self.database.build()
            logger.info("Rebuilt Annoy index")

# Global instance
vector_db_manager = VectorDatabaseManager() 
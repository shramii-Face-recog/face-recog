"""
Cache Manager for Face Recognition System
Handles Redis caching for improved performance
"""
import json
import pickle
import numpy as np
from typing import Optional, Dict, Any, List
import logging
import hashlib
import time
from config import config

# Redis import with fallback
try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False

logger = logging.getLogger(__name__)

class CacheManager:
    """Redis-based cache manager"""
    
    def __init__(self):
        self.redis_client = None
        self.enabled = config.performance.enable_redis_cache
        self.ttl = config.performance.cache_ttl_seconds
        self.key_prefix = "face_recognition:"
        
        if self.enabled:
            self._initialize_redis()
    
    def _initialize_redis(self):
        """Initialize Redis connection"""
        if not REDIS_AVAILABLE:
            logger.warning("Redis not available, caching disabled")
            self.enabled = False
            return
        
        try:
            self.redis_client = redis.Redis(
                host=config.database.redis_host,
                port=config.database.redis_port,
                db=config.database.redis_db,
                password=config.database.redis_password,
                decode_responses=False,  # We'll handle binary data
                socket_timeout=5.0,
                socket_connect_timeout=5.0,
                retry_on_timeout=True,
                health_check_interval=30
            )
            
            # Test connection
            self.redis_client.ping()
            logger.info("Redis cache initialized successfully")
            
        except Exception as e:
            logger.warning(f"Failed to initialize Redis cache: {str(e)}")
            self.enabled = False
            self.redis_client = None
    
    def _generate_cache_key(self, key_type: str, identifier: str, *args) -> str:
        """Generate cache key with optional arguments"""
        if args:
            # Create hash of arguments for consistent key generation
            args_str = "_".join(str(arg) for arg in args)
            args_hash = hashlib.md5(args_str.encode()).hexdigest()[:8]
            return f"{self.key_prefix}{key_type}:{identifier}:{args_hash}"
        else:
            return f"{self.key_prefix}{key_type}:{identifier}"
    
    def store_face_encoding(self, employee_id: str, encoding: np.ndarray, metadata: Dict = None) -> bool:
        """Store face encoding in cache"""
        if not self.enabled:
            return False
        
        try:
            cache_key = self._generate_cache_key("encoding", employee_id)
            
            # Prepare data for caching
            cache_data = {
                'encoding': encoding.tolist(),
                'metadata': metadata or {},
                'timestamp': time.time(),
                'shape': encoding.shape,
                'dtype': str(encoding.dtype)
            }
            
            # Serialize and store
            serialized_data = pickle.dumps(cache_data)
            self.redis_client.setex(cache_key, self.ttl, serialized_data)
            
            logger.debug(f"Stored face encoding for employee {employee_id} in cache")
            return True
            
        except Exception as e:
            logger.warning(f"Failed to store face encoding in cache: {str(e)}")
            return False
    
    def get_face_encoding(self, employee_id: str) -> Optional[Dict]:
        """Retrieve face encoding from cache"""
        if not self.enabled:
            return None
        
        try:
            cache_key = self._generate_cache_key("encoding", employee_id)
            cached_data = self.redis_client.get(cache_key)
            
            if cached_data:
                data = pickle.loads(cached_data)
                
                # Reconstruct numpy array
                encoding = np.array(data['encoding'], dtype=data['dtype']).reshape(data['shape'])
                
                return {
                    'encoding': encoding,
                    'metadata': data['metadata'],
                    'timestamp': data['timestamp']
                }
            
            return None
            
        except Exception as e:
            logger.warning(f"Failed to retrieve face encoding from cache: {str(e)}")
            return None
    
    def store_recognition_result(self, image_hash: str, result: Dict, ttl: Optional[int] = None) -> bool:
        """Store recognition result in cache"""
        if not self.enabled:
            return False
        
        try:
            cache_key = self._generate_cache_key("recognition", image_hash)
            
            # Prepare result for caching (remove non-serializable items)
            cache_result = result.copy()
            if 'timestamp' not in cache_result:
                cache_result['timestamp'] = time.time()
            
            # Serialize and store
            serialized_result = json.dumps(cache_result, default=str)
            cache_ttl = ttl or min(self.ttl, 300)  # Shorter TTL for recognition results
            
            self.redis_client.setex(cache_key, cache_ttl, serialized_result)
            
            logger.debug(f"Stored recognition result for image hash {image_hash[:8]} in cache")
            return True
            
        except Exception as e:
            logger.warning(f"Failed to store recognition result in cache: {str(e)}")
            return False
    
    def get_recognition_result(self, image_hash: str) -> Optional[Dict]:
        """Retrieve recognition result from cache"""
        if not self.enabled:
            return None
        
        try:
            cache_key = self._generate_cache_key("recognition", image_hash)
            cached_result = self.redis_client.get(cache_key)
            
            if cached_result:
                result = json.loads(cached_result.decode('utf-8'))
                logger.debug(f"Retrieved recognition result for image hash {image_hash[:8]} from cache")
                return result
            
            return None
            
        except Exception as e:
            logger.warning(f"Failed to retrieve recognition result from cache: {str(e)}")
            return None
    
    def store_processed_image(self, image_hash: str, processed_image: np.ndarray, processing_metadata: Dict = None) -> bool:
        """Store processed image in cache"""
        if not self.enabled:
            return False
        
        try:
            cache_key = self._generate_cache_key("processed_image", image_hash)
            
            # Prepare data for caching
            cache_data = {
                'image': processed_image.tolist(),
                'shape': processed_image.shape,
                'dtype': str(processed_image.dtype),
                'metadata': processing_metadata or {},
                'timestamp': time.time()
            }
            
            # Serialize and store with shorter TTL for images
            serialized_data = pickle.dumps(cache_data)
            image_ttl = min(self.ttl, 600)  # Max 10 minutes for processed images
            
            self.redis_client.setex(cache_key, image_ttl, serialized_data)
            
            logger.debug(f"Stored processed image for hash {image_hash[:8]} in cache")
            return True
            
        except Exception as e:
            logger.warning(f"Failed to store processed image in cache: {str(e)}")
            return False
    
    def get_processed_image(self, image_hash: str) -> Optional[Dict]:
        """Retrieve processed image from cache"""
        if not self.enabled:
            return None
        
        try:
            cache_key = self._generate_cache_key("processed_image", image_hash)
            cached_data = self.redis_client.get(cache_key)
            
            if cached_data:
                data = pickle.loads(cached_data)
                
                # Reconstruct numpy array
                image = np.array(data['image'], dtype=data['dtype']).reshape(data['shape'])
                
                return {
                    'processed_image': image,
                    'metadata': data['metadata'],
                    'timestamp': data['timestamp']
                }
            
            return None
            
        except Exception as e:
            logger.warning(f"Failed to retrieve processed image from cache: {str(e)}")
            return None
    
    def invalidate_employee_cache(self, employee_id: str) -> bool:
        """Invalidate all cache entries for an employee"""
        if not self.enabled:
            return False
        
        try:
            # Get all keys related to this employee
            pattern = f"{self.key_prefix}*:{employee_id}*"
            keys = self.redis_client.keys(pattern)
            
            if keys:
                self.redis_client.delete(*keys)
                logger.info(f"Invalidated {len(keys)} cache entries for employee {employee_id}")
            
            return True
            
        except Exception as e:
            logger.warning(f"Failed to invalidate cache for employee {employee_id}: {str(e)}")
            return False
    
    def clear_all_cache(self) -> bool:
        """Clear all face recognition cache"""
        if not self.enabled:
            return False
        
        try:
            pattern = f"{self.key_prefix}*"
            keys = self.redis_client.keys(pattern)
            
            if keys:
                self.redis_client.delete(*keys)
                logger.info(f"Cleared {len(keys)} cache entries")
            
            return True
            
        except Exception as e:
            logger.warning(f"Failed to clear cache: {str(e)}")
            return False
    
    def get_cache_stats(self) -> Dict:
        """Get cache statistics"""
        if not self.enabled:
            return {'enabled': False, 'message': 'Cache not enabled'}
        
        try:
            info = self.redis_client.info('memory')
            
            # Count keys by type
            pattern = f"{self.key_prefix}*"
            all_keys = self.redis_client.keys(pattern)
            
            key_counts = {
                'encoding': 0,
                'recognition': 0,
                'processed_image': 0,
                'other': 0
            }
            
            for key in all_keys:
                key_str = key.decode('utf-8') if isinstance(key, bytes) else key
                if ':encoding:' in key_str:
                    key_counts['encoding'] += 1
                elif ':recognition:' in key_str:
                    key_counts['recognition'] += 1
                elif ':processed_image:' in key_str:
                    key_counts['processed_image'] += 1
                else:
                    key_counts['other'] += 1
            
            return {
                'enabled': True,
                'total_keys': len(all_keys),
                'key_counts': key_counts,
                'memory_used_mb': round(info.get('used_memory', 0) / 1024 / 1024, 2),
                'max_memory_mb': round(info.get('maxmemory', 0) / 1024 / 1024, 2) if info.get('maxmemory', 0) > 0 else 'unlimited',
                'hit_rate': info.get('keyspace_hits', 0) / max(info.get('keyspace_hits', 0) + info.get('keyspace_misses', 0), 1)
            }
            
        except Exception as e:
            logger.warning(f"Failed to get cache stats: {str(e)}")
            return {'enabled': True, 'error': str(e)}
    
    def health_check(self) -> bool:
        """Check if cache is healthy"""
        if not self.enabled:
            return False
        
        try:
            self.redis_client.ping()
            return True
        except Exception as e:
            logger.warning(f"Cache health check failed: {str(e)}")
            return False
    
    def calculate_image_hash(self, image: np.ndarray) -> str:
        """Calculate hash for image caching"""
        # Create a hash based on image content
        image_bytes = image.tobytes()
        return hashlib.sha256(image_bytes).hexdigest()
    
    def batch_store_encodings(self, employee_encodings: Dict[str, np.ndarray], metadata: Dict[str, Dict] = None) -> int:
        """Batch store multiple face encodings"""
        if not self.enabled:
            return 0
        
        stored_count = 0
        metadata = metadata or {}
        
        try:
            # Use Redis pipeline for batch operations
            pipe = self.redis_client.pipeline()
            
            for employee_id, encoding in employee_encodings.items():
                try:
                    cache_key = self._generate_cache_key("encoding", employee_id)
                    
                    cache_data = {
                        'encoding': encoding.tolist(),
                        'metadata': metadata.get(employee_id, {}),
                        'timestamp': time.time(),
                        'shape': encoding.shape,
                        'dtype': str(encoding.dtype)
                    }
                    
                    serialized_data = pickle.dumps(cache_data)
                    pipe.setex(cache_key, self.ttl, serialized_data)
                    stored_count += 1
                    
                except Exception as e:
                    logger.warning(f"Failed to prepare encoding for employee {employee_id}: {str(e)}")
            
            # Execute batch operation
            pipe.execute()
            logger.info(f"Batch stored {stored_count} face encodings in cache")
            
        except Exception as e:
            logger.warning(f"Failed to batch store encodings: {str(e)}")
        
        return stored_count
    
    def get_memory_usage_by_type(self) -> Dict[str, int]:
        """Get memory usage breakdown by cache type"""
        if not self.enabled:
            return {}
        
        try:
            pattern = f"{self.key_prefix}*"
            keys = self.redis_client.keys(pattern)
            
            usage_by_type = {
                'encoding': 0,
                'recognition': 0,
                'processed_image': 0,
                'other': 0
            }
            
            for key in keys:
                try:
                    key_str = key.decode('utf-8') if isinstance(key, bytes) else key
                    memory_usage = self.redis_client.memory_usage(key)
                    
                    if ':encoding:' in key_str:
                        usage_by_type['encoding'] += memory_usage
                    elif ':recognition:' in key_str:
                        usage_by_type['recognition'] += memory_usage
                    elif ':processed_image:' in key_str:
                        usage_by_type['processed_image'] += memory_usage
                    else:
                        usage_by_type['other'] += memory_usage
                        
                except Exception:
                    continue
            
            # Convert to MB
            for cache_type in usage_by_type:
                usage_by_type[cache_type] = round(usage_by_type[cache_type] / 1024 / 1024, 2)
            
            return usage_by_type
            
        except Exception as e:
            logger.warning(f"Failed to get memory usage by type: {str(e)}")
            return {}

# In-memory fallback cache for when Redis is not available
class InMemoryCache:
    """Simple in-memory cache fallback"""
    
    def __init__(self, max_size: int = 1000):
        self.cache = {}
        self.max_size = max_size
        self.access_times = {}
    
    def get(self, key: str) -> Optional[Any]:
        """Get item from cache"""
        if key in self.cache:
            self.access_times[key] = time.time()
            return self.cache[key]
        return None
    
    def set(self, key: str, value: Any, ttl: int = None):
        """Set item in cache"""
        # Simple LRU eviction if cache is full
        if len(self.cache) >= self.max_size and key not in self.cache:
            # Remove least recently used item
            lru_key = min(self.access_times.keys(), key=lambda k: self.access_times[k])
            del self.cache[lru_key]
            del self.access_times[lru_key]
        
        self.cache[key] = value
        self.access_times[key] = time.time()
    
    def delete(self, key: str):
        """Delete item from cache"""
        if key in self.cache:
            del self.cache[key]
            del self.access_times[key]
    
    def clear(self):
        """Clear all cache"""
        self.cache.clear()
        self.access_times.clear()
    
    def size(self) -> int:
        """Get cache size"""
        return len(self.cache)

class CacheManagerWithFallback:
    """Cache manager with Redis and in-memory fallback"""
    
    def __init__(self):
        self.redis_cache = CacheManager()
        self.memory_cache = InMemoryCache()
        self.use_redis = self.redis_cache.enabled
    
    def store_face_encoding(self, employee_id: str, encoding: np.ndarray, metadata: Dict = None) -> bool:
        """Store face encoding with fallback"""
        if self.use_redis:
            return self.redis_cache.store_face_encoding(employee_id, encoding, metadata)
        else:
            try:
                cache_data = {
                    'encoding': encoding,
                    'metadata': metadata or {},
                    'timestamp': time.time()
                }
                self.memory_cache.set(f"encoding:{employee_id}", cache_data)
                return True
            except Exception as e:
                logger.warning(f"Failed to store in memory cache: {str(e)}")
                return False
    
    def get_face_encoding(self, employee_id: str) -> Optional[Dict]:
        """Get face encoding with fallback"""
        if self.use_redis:
            return self.redis_cache.get_face_encoding(employee_id)
        else:
            return self.memory_cache.get(f"encoding:{employee_id}")
    
    def health_check(self) -> Dict:
        """Combined health check"""
        redis_healthy = self.redis_cache.health_check() if self.use_redis else False
        
        return {
            'redis_enabled': self.use_redis,
            'redis_healthy': redis_healthy,
            'memory_cache_size': self.memory_cache.size(),
            'fallback_active': not self.use_redis
        }

# Global instance
cache_manager = CacheManagerWithFallback() 
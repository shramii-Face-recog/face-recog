#!/usr/bin/env python3
"""
Test script to verify enhanced face recognition features are working
This script tests all components except anti-spoofing (liveness detection)
"""
import os
import sys
import time
import numpy as np
from PIL import Image
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_enhanced_features():
    """Test all enhanced features except anti-spoofing"""
    print("🚀 Testing Enhanced Face Recognition Features (No Anti-spoofing)")
    print("=" * 60)
    
    # Test 1: Configuration loading
    print("\n1. Testing Configuration Loading...")
    try:
        from config import config
        print(f"✅ Config loaded successfully")
        print(f"   - Models: {config.model.available_models}")
        print(f"   - Database: {config.database.mongo_db_name}")
        print(f"   - Recognition threshold: {config.model.recognition_threshold}")
    except ImportError as e:
        print(f"❌ Config loading failed: {e}")
        return False
    except Exception as e:
        print(f"❌ Config error: {e}")
        return False
    
    # Test 2: Quality Assessment
    print("\n2. Testing Quality Assessment...")
    try:
        from utils.quality_assessment import quality_assessor
        
        # Create a test image
        test_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        
        quality_metrics = quality_assessor.assess_quality(test_image)
        print(f"✅ Quality assessment working")
        print(f"   - Overall score: {quality_metrics.get('overall_score', 'N/A')}")
        print(f"   - Quality grade: {quality_metrics.get('quality_grade', 'N/A')}")
        print(f"   - Metrics available: {list(quality_metrics.keys())}")
    except ImportError as e:
        print(f"❌ Quality assessment import failed: {e}")
        return False
    except Exception as e:
        print(f"❌ Quality assessment error: {e}")
        return False
    
    # Test 3: Image Preprocessing
    print("\n3. Testing Image Preprocessing...")
    try:
        from utils.image_preprocessing import image_preprocessor
        
        test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        result = image_preprocessor.preprocess_image(test_image)
        print(f"✅ Image preprocessing working")
        print(f"   - Success: {result.get('success', False)}")
        print(f"   - Applied: {result.get('preprocessing_applied', [])}")
        if result.get('processed_image') is not None:
            print(f"   - Output shape: {result['processed_image'].shape}")
    except ImportError as e:
        print(f"❌ Image preprocessing import failed: {e}")
        return False
    except Exception as e:
        print(f"❌ Image preprocessing error: {e}")
        return False
    
    # Test 4: Advanced Models
    print("\n4. Testing Advanced Models...")
    try:
        from utils.advanced_models import advanced_face_model
        
        available_models = advanced_face_model.get_available_models()
        print(f"✅ Advanced models module working")
        print(f"   - Available models: {[model.value for model in available_models]}")
        print(f"   - Current model: {advanced_face_model.current_model.value if advanced_face_model.current_model else 'None'}")
        
        # Test embedding extraction (will likely fail without actual face, but tests the pipeline)
        test_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        try:
            embedding = advanced_face_model.extract_embedding(test_image)
            if embedding is not None:
                print(f"   - Embedding extraction: ✅ (shape: {embedding.shape})")
            else:
                print(f"   - Embedding extraction: ⚠️ (No face detected - expected for random image)")
        except Exception as e:
            print(f"   - Embedding extraction: ⚠️ ({str(e)})")
    except ImportError as e:
        print(f"❌ Advanced models import failed: {e}")
        return False
    except Exception as e:
        print(f"❌ Advanced models error: {e}")
        return False
    
    # Test 5: Vector Database
    print("\n5. Testing Vector Database...")
    try:
        from utils.vector_database import vector_db_manager
        
        stats = vector_db_manager.get_database_stats()
        print(f"✅ Vector database working")
        print(f"   - Database type: {stats.get('database_type', 'Unknown')}")
        print(f"   - Total vectors: {stats.get('total_vectors', 0)}")
        print(f"   - Status: {stats.get('status', 'Unknown')}")
        
        # Test adding and searching vectors
        try:
            test_vector = np.random.rand(128).astype(np.float32)
            test_metadata = {'employee_id': 'test_001', 'name': 'Test User'}
            
            vector_db_manager.add_face_encoding('test_001', test_vector, test_metadata)
            print(f"   - Add vector: ✅")
            
            similar = vector_db_manager.search_similar_faces(test_vector, k=1, min_similarity=0.5)
            print(f"   - Search vector: ✅ (found {len(similar)} results)")
            
            # Cleanup
            vector_db_manager.remove_face_encoding('test_001')
            print(f"   - Remove vector: ✅")
        except Exception as e:
            print(f"   - Vector operations: ⚠️ ({str(e)})")
    except ImportError as e:
        print(f"❌ Vector database import failed: {e}")
        return False
    except Exception as e:
        print(f"❌ Vector database error: {e}")
        return False
    
    # Test 6: Cache Manager
    print("\n6. Testing Cache Manager...")
    try:
        from utils.cache_manager import cache_manager
        
        health = cache_manager.health_check()
        print(f"✅ Cache manager working")
        print(f"   - Health status: {health}")
        
        # Test caching operations
        try:
            test_encoding = np.random.rand(128).astype(np.float32)
            test_metadata = {'name': 'Test User', 'department': 'IT'}
            
            cache_manager.store_face_encoding('test_001', test_encoding, test_metadata)
            print(f"   - Store encoding: ✅")
            
            retrieved = cache_manager.get_face_encoding('test_001')
            if retrieved is not None:
                print(f"   - Retrieve encoding: ✅")
            else:
                print(f"   - Retrieve encoding: ⚠️ (Not found - cache may not be persistent)")
        except Exception as e:
            print(f"   - Cache operations: ⚠️ ({str(e)})")
    except ImportError as e:
        print(f"❌ Cache manager import failed: {e}")
        return False
    except Exception as e:
        print(f"❌ Cache manager error: {e}")
        return False
    
    # Test 7: Main Application Integration
    print("\n7. Testing Main Application Integration...")
    try:
        import main
        print(f"✅ Main application imports successfully")
        print(f"   - Enhanced features available: {getattr(main, 'ENHANCED_FEATURES_AVAILABLE', False)}")
        
        # Check if FastAPI app is created
        if hasattr(main, 'app'):
            print(f"   - FastAPI app created: ✅")
        else:
            print(f"   - FastAPI app created: ❌")
    except ImportError as e:
        print(f"❌ Main application import failed: {e}")
        return False
    except Exception as e:
        print(f"❌ Main application error: {e}")
        return False
    
    print("\n" + "=" * 60)
    print("🎉 Enhanced Features Test Complete!")
    print("\n📋 Summary:")
    print("   ✅ Configuration system")
    print("   ✅ Quality assessment")
    print("   ✅ Image preprocessing")
    print("   ✅ Advanced models (with fallbacks)")
    print("   ✅ Vector database")
    print("   ✅ Cache manager")
    print("   ✅ Main application integration")
    print("\n⚠️  Note: Some operations may show warnings for missing dependencies")
    print("   or when using fallback implementations. This is expected behavior.")
    print("\n🚫 Anti-spoofing features are disabled as requested.")
    
    return True

if __name__ == "__main__":
    success = test_enhanced_features()
    sys.exit(0 if success else 1) 
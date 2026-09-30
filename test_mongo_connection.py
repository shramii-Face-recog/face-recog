#!/usr/bin/env python3
"""
MongoDB Connection Test Script
This script tests the MongoDB connection to ensure it matches the shramikBE configuration.
"""

import os
from pymongo import MongoClient
from datetime import datetime
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_mongodb_connection():
    """Test MongoDB connection with the correct configuration"""
    
    # Use the same MongoDB URL as shramikBE
    MONGO_URL = os.getenv("MONGO_URL", "mongodb+srv://ankit3001yadav:ankit5423%40@daily-earn.ju6ec.mongodb.net/")
    
    logger.info(f"Testing MongoDB connection to: {MONGO_URL}")
    
    try:
        # Create MongoDB client with timeouts
        client = MongoClient(
            MONGO_URL,
            serverSelectionTimeoutMS=30000,  # 30 second timeout
            connectTimeoutMS=20000,          # 20 second connection timeout
            socketTimeoutMS=20000,           # 20 second socket timeout
            maxPoolSize=10,
            retryWrites=True
        )
        
        # Test connection
        logger.info("Testing connection with ping...")
        result = client.admin.command('ping')
        logger.info(f"Ping successful: {result}")
        
        # Access the database
        db = client.shramii
        logger.info(f"Connected to database: {db.name}")
        
        # Access the face_encodings collection
        face_encodings_collection = db.face_encodings
        logger.info(f"Accessing collection: {face_encodings_collection.name}")
        
        # Test collection operations
        logger.info("Testing collection operations...")
        
        # Count documents
        count = face_encodings_collection.count_documents({})
        logger.info(f"Face encodings collection has {count} documents")
        
        # List collections in the database
        collections = db.list_collection_names()
        logger.info(f"Available collections in database: {collections}")
        
        # Test insert/delete operation
        test_doc = {
            "employee_id": "test_connection",
            "name": "Test User",
            "department": "IT",
            "encoding": [0.1, 0.2, 0.3],  # Dummy encoding
            "created_at": datetime.now(),
            "updated_at": datetime.now(),
            "active": True
        }
        
        logger.info("Testing insert operation...")
        result = face_encodings_collection.insert_one(test_doc)
        logger.info(f"Insert successful, ID: {result.inserted_id}")
        
        # Clean up test document
        logger.info("Cleaning up test document...")
        delete_result = face_encodings_collection.delete_one({"employee_id": "test_connection"})
        logger.info(f"Delete successful, deleted count: {delete_result.deleted_count}")
        
        logger.info("✅ MongoDB connection test PASSED!")
        return True
        
    except Exception as e:
        logger.error(f"❌ MongoDB connection test FAILED: {str(e)}")
        return False
    
    finally:
        try:
            client.close()
            logger.info("MongoDB connection closed")
        except:
            pass

if __name__ == "__main__":
    success = test_mongodb_connection()
    exit(0 if success else 1) 
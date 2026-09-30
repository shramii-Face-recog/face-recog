#!/bin/bash

echo "🚀 Setting up Face Recognition Service..."

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source venv/bin/activate

# Install requirements
echo "📥 Installing dependencies..."
pip install -r requirements.txt

# Create uploads directory
mkdir -p uploads

echo "✅ Setup complete!"
echo ""
echo "🏃 To start the service:"
echo "  source venv/bin/activate"
echo "  uvicorn main:app --reload --host 0.0.0.0 --port 8000"
echo ""
echo "📖 API Documentation will be available at:"
echo "  http://localhost:8000/docs"
echo ""
echo "🔍 Health check:"
echo "  curl http://localhost:8000/health" 
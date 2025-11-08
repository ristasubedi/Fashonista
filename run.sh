#!/bin/bash

# Fashionista - Quick Start Script

echo "🚀 Starting Fashionista - AI Fashion Recommendation System"
echo "======================================================"
echo ""

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 is not installed. Please install Python 3.10 or higher."
    exit 1
fi

echo "✅ Python found: $(python3 --version)"
echo ""

# Check if required data files exist
if [ ! -f "data/features.pkl" ]; then
    echo "⚠️  Warning: data/features.pkl not found!"
    echo "   Please run the Jupyter notebook first to extract features."
    echo ""
fi

if [ ! -f "data/clusters.pkl" ]; then
    echo "⚠️  Warning: data/clusters.pkl not found!"
    echo "   Please run the Jupyter notebook first to create clusters."
    echo ""
fi

# Install dependencies if needed
echo "📦 Checking dependencies..."
if ! python3 -c "import streamlit" &> /dev/null; then
    echo "Installing required packages..."
    pip3 install -r requirements.txt
else
    echo "✅ Dependencies already installed"
fi

echo ""
echo "🌐 Launching web application..."
echo "   The app will open in your default browser at http://localhost:8501"
echo ""
echo "   Press Ctrl+C to stop the server"
echo ""

# Run Streamlit app
streamlit run app.py

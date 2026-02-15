#!/bin/bash
# Wine Quality MLOps - Setup Script
# Run this script to set up the project

set -e

echo "🍷 Wine Quality MLOps - Setup Script"
echo "====================================="

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${GREEN}✓${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}⚠${NC} $1"
}

print_error() {
    echo -e "${RED}✗${NC} $1"
}

# Check Python version
echo ""
echo "Checking prerequisites..."
if command -v python3 &> /dev/null; then
    PYTHON_VERSION=$(python3 -c 'import sys; print(".".join(map(str, sys.version_info[:2])))')
    print_status "Python $PYTHON_VERSION found"
else
    print_error "Python 3 is required but not installed."
    exit 1
fi

# Create virtual environment
echo ""
echo "Setting up virtual environment..."
if [ ! -d "venv" ]; then
    python3 -m venv venv
    print_status "Virtual environment created"
else
    print_warning "Virtual environment already exists"
fi

# Activate virtual environment
source venv/bin/activate
print_status "Virtual environment activated"

# Install dependencies
echo ""
echo "Installing dependencies..."
pip install --upgrade pip > /dev/null
pip install -r requirements.txt > /dev/null
print_status "Dependencies installed"

# Download dataset
echo ""
echo "Downloading dataset..."
mkdir -p data
if [ ! -f "data/winequality-red.csv" ]; then
    curl -s -o data/winequality-red.csv "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
    if [ -f "data/winequality-red.csv" ]; then
        print_status "Dataset downloaded"
    else
        print_warning "Could not download dataset. Please download manually from:"
        echo "    https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
    fi
else
    print_warning "Dataset already exists"
fi

# Initialize DVC
echo ""
echo "Setting up DVC..."
if [ ! -d ".dvc" ]; then
    dvc init
    print_status "DVC initialized"
else
    print_warning "DVC already initialized"
fi

# Initialize Git (if not already)
echo ""
echo "Setting up Git..."
if [ ! -d ".git" ]; then
    git init
    print_status "Git repository initialized"
else
    print_warning "Git repository already exists"
fi

# Create directories
echo ""
echo "Creating directories..."
mkdir -p models metrics plots
print_status "Directories created"

# Summary
echo ""
echo "====================================="
echo -e "${GREEN}🎉 Setup complete!${NC}"
echo "====================================="
echo ""
echo "Next steps:"
echo "  1. Activate virtual environment: source venv/bin/activate"
echo "  2. Train baseline model: cd src && python train.py"
echo "  3. Run hyperparameter tuning: python tune.py --n-trials 50"
echo "  4. View MLflow UI: mlflow ui"
echo "  5. Run tests: pytest tests/ -v"
echo ""
echo "For Docker deployment:"
echo "  docker-compose up -d"
echo ""
echo "Happy MLOps! 🚀"

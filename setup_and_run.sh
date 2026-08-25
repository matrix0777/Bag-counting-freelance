#!/bin/bash

echo "============================================"
echo "Bag Counting System - Setup and Run"
echo "============================================"
echo

# Check if virtual environment exists
if [ ! -d ".venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv .venv

    if [ $? -ne 0 ]; then
        echo "Failed to create virtual environment"
        exit 1
    fi
fi

echo "Activating virtual environment..."
source .venv/bin/activate

echo
echo "Installing/upgrading dependencies..."
python -m pip install --upgrade pip
pip install -r requirements.txt

if [ $? -ne 0 ]; then
    echo "Failed to install dependencies"
    exit 1
fi

echo
echo "Checking for .env file..."
if [ ! -f ".env" ]; then
    echo "Creating .env from template..."
    cp .env.example .env
    echo
    echo "Please edit .env file with your configuration before running."
    echo "Opening .env in default editor..."
    ${EDITOR:-nano} .env
fi

echo
echo "============================================"
echo "Starting Bag Counting System..."
echo "============================================"
echo
echo "Controls:"
echo "  Q - Quit"
echo "  R - Reset counter"
echo "  S - Save screenshot"
echo

python main.py

echo
echo "System terminated."

# Book Breaker & Analysis Engine

A GPU-accelerated book processing pipeline that extracts text from PDFs using **Docling**, performs NLP analysis (spaCy, NLTK), extracts questions, and generates RAG-ready smart chunks.

## Features
- **GPU-Accelerated Extraction**: Uses NVIDIA RTX GPUs for lightning-fast PDF parsing via Docling.
- **RAG-Ready Pipeline**: Exports text in Markdown and JSON formats with contextual enrichment.
- **Smart Chunking**: Uses `HybridChunker` for tokenization-aware, structure-preserving splits.
- **NLP Analysis**: Automated sentence splitting, POS tagging, sentiment analysis, and question extraction.
- **Desktop UI**: Polished dark-themed Tkinter interface for easy book processing.

## Tech Stack
- **Docling**: High-fidelity PDF document conversion.
- **PyTorch**: CUDA-accelerated deep learning.
- **spaCy & NLTK**: Natural Language Processing.
- **Tkinter**: Desktop GUI.

## Setup
1. Create a virtual environment: `python -m venv .venv`
2. Install dependencies: `pip install -r Libgen/requirements.txt`
3. Install PyTorch with CUDA support (e.g., CUDA 12.1).
4. Run via `Libgen/book_ui.py` or the desktop shortcut.

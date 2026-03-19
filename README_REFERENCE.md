# Book Breaker & Analysis Engine — Automated Desktop App

## 🎯 Purpose
A powerful data ingestion engine specifically designed for "thick" data—books, long-form academic papers, or massive industry reports. It automatically breaks large files down into chapters and 100k-length chunks to make them processable by LLMs without hitting context limits.

## 🛠️ How to Use It
1. Use the **Book Breaker** shortcut on your Desktop.
2. Select any book file (PDF/EPUB/MOBI).
3. Click "Run Full Analysis" — the app will automatically:
   - Extract raw text
   - Split into sentences (spaCy)
   - Perform text analysis (Sentiment, POS, Word Cloud)
   - Extract questions
   - **Chunk into 100k character files** for LLM ingestion

All artifacts are saved in your chosen output folder organized by book title.

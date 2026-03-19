---
description: how to download a book and run the full analysis pipeline
---

# Download Book & Run Analysis Pipeline

## Prerequisites
- The book analysis scripts are located in `c:\Users\steve\Documents\Python School\2_Operational_Support\Book_Breaker_and_Analysis_Engine\Libgen\`
- Output files go to `c:\Users\steve\Documents\Python School\2_Operational_Support\Book_Breaker_and_Analysis_Engine\Libgen\output\`

## Step 1: Download the Book

Use the browser tool to navigate to a book source and download the file.
The downloaded file should be saved to the `output/` folder inside the Libgen directory.

### LibGen / WeLib Sources (try in order)
1. **welib.org** — Login required (stevenau281@gmail.com / Lawof1!!)  
   - Cloudflare CAPTCHA may require user to solve manually first  
   - Search for the book title, click the result, click download  
   - May enforce a 30-second wait before download link becomes active
2. **libgen.is** — No login required  
   - Go to https://libgen.is, search for book title  
   - Click a mirror link (library.lol or libgen.lc)  
   - Click the download link on the mirror page
3. **libgen.rs** — Alternate mirror, same process as libgen.is
4. **libgen.st** — Alternate mirror, same process as libgen.is
5. **library.lol** — Direct mirror, simplest download pages

### Download Format Preference
Prefer **EPUB** > **PDF** > **MOBI** (EPUB extracts cleanest text)

### Important Notes
- If Cloudflare blocks access, ask the user to solve the CAPTCHA first, then resume
- If a site enforces a countdown timer, use the browser `wait` tool for the required seconds
- After download, confirm the file exists in the output folder before proceeding

## Step 2: Run the Processing Pipeline

Once a book file (PDF/EPUB/MOBI) is in the output folder, run the full analysis pipeline.
The pipeline uses the existing Python scripts in the Libgen folder:

### 2a. Extract Text
The `book_ui.py` or `utils.py` functions handle text extraction:
- PDF → `convert_pdf_to_txt(file_path)`
- EPUB → `convert_epub_to_txt(file_path)`
- MOBI → `convert_mobi_to_txt(file_path)`

### 2b. Split into Sentences
```
python text_processor.py
```
Uses spaCy to split raw text into sentences → saves as `*_sentences.json`

### 2c. Text Analysis
```
python text_analysis.py <sentences.json> <output_analysis_folder>
```
Creates: `Lexicon.csv`, `wordcloud.png`, sentiment/POS/bigram analysis

### 2d. Extract Questions
Uses `questions.py` → `find_questions()` to filter question sentences

### 2e. Chunk into 100k Files
Split the raw text into files of ~100,000 characters each for LLM processing.
Save in a `100k_chunks/` subfolder.

### 2f. Summarize (Optional)
Run `Book paragraph condenser.py` for BART-based summarization of sentence chunks.

## Output Structure
```
output/
└── <BookName>/
    ├── raw_text.txt
    ├── <bookname>_sentences.json
    ├── <bookname>_questions.txt
    ├── analysis/
    │   ├── text_analysis/
    │   │   └── Lexicon.csv
    │   └── visualizations/
    │       └── wordcloud.png
    └── 100k_chunks/
        ├── chunk_001.txt
        ├── chunk_002.txt
        └── ...
```

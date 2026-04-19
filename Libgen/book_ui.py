"""
Book Breaker — Desktop Application
Drop in a book file (PDF/EPUB/MOBI) and the full analysis pipeline runs automatically:
  1. Extract raw text
  2. Split into sentences (spaCy)
  3. Text analysis (POS, sentiment, bigrams, word cloud)
  4. Extract questions
  5. Chunk into ~100k character files for LLM processing
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import json
import os
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

# Add script directory to path so imports work from shortcuts
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from text_processor import process_text_to_sentences
from text_analysis import analyze_text
from questions import find_questions, save_questions_to_file
from open_notebook_client import OpenNotebookClient

# ── Docling (GPU-accelerated text extraction) ────────────────────────────────
try:
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
    from docling.datamodel.pipeline_options import ThreadedPdfPipelineOptions, PdfPipelineOptions
    from docling.datamodel.base_models import InputFormat
    from docling.chunking import HybridChunker
    DOCLING_AVAILABLE = True
except ImportError:
    DOCLING_AVAILABLE = False

# Fallback imports for when Docling is not available
try:
    from PyPDF2 import PdfReader
    PYPDF2_AVAILABLE = True
except ImportError:
    PYPDF2_AVAILABLE = False

try:
    from ebooklib import epub
    from bs4 import BeautifulSoup
    EPUB_AVAILABLE = True
except ImportError:
    EPUB_AVAILABLE = False

try:
    import mobi
    import html2text as html2text_mod
    MOBI_AVAILABLE = True
except ImportError:
    MOBI_AVAILABLE = False


# ─── Colours & Styling ──────────────────────────────────────────────────────

BG_DARK      = "#1a1b2e"
BG_CARD      = "#242640"
BG_INPUT     = "#2d2f4e"
ACCENT       = "#7c6aef"
ACCENT_HOVER = "#6a56e0"
TEXT_LIGHT   = "#e8e6f0"
TEXT_DIM     = "#8b89a0"
SUCCESS      = "#43d9a2"
ERROR        = "#ef6a6a"
BORDER       = "#3a3c5c"


# ─── Pipeline Functions ─────────────────────────────────────────────────────

def extract_text_from_file(file_path: str) -> tuple:
    """Extract text using GPU-accelerated Docling, with EPUB/MOBI/PyPDF2 fallback.
    Returns (plain_text, docling_document_or_None).
    """
    if not os.path.exists(file_path):
        return None, None

    text = ""
    dl_doc = None
    ext = os.path.splitext(file_path)[1].lower()

    # ── EPUB support ──
    if ext == ".epub" and EPUB_AVAILABLE:
        try:
            book = epub.read_epub(file_path)
            parts = []
            for item in book.get_items():
                if isinstance(item, epub.EpubHtml):
                    soup = BeautifulSoup(item.get_content(), "html.parser")
                    parts.append(soup.get_text())
            text = "\n".join(parts)
            text = text.replace("\x00", "").replace("\0", "")
            if text:
                return text, None
        except Exception as e:
            print(f"EPUB extraction failed: {e}")

    # ── MOBI support ──
    if ext == ".mobi" and MOBI_AVAILABLE:
        try:
            book = mobi.read(file_path)
            html_content = book.main
            h = html2text_mod.HTML2Text()
            h.ignore_links = True
            text = h.handle(html_content)
            text = text.replace("\x00", "").replace("\0", "")
            if text:
                return text, None
        except Exception as e:
            print(f"MOBI extraction failed: {e}")

    # ── PDF: Docling (GPU) then PyPDF2 fallback ──
    if ext == ".pdf" and DOCLING_AVAILABLE:
        # GPU-accelerated pipeline – conservative memory settings to avoid
        # std::bad_alloc / ArrayMemoryError on large or image-heavy PDFs.
        #
        # Key levers:
        #   images_scale  – rasterisation resolution fed to layout model
        #                   (0.5 = half-res ≈ ¼ memory per page, still fine
        #                   for text-heavy books)
        #   num_threads   – concurrent pages being rasterised in C++ (each
        #                   one holds a full page bitmap in system RAM)
        #   queue_max_size – max pages buffered between pipeline stages
        pipeline_options = ThreadedPdfPipelineOptions(
            accelerator_options=AcceleratorOptions(
                device=AcceleratorDevice.CUDA,
                num_threads=2,
            ),
            layout_batch_size=1,
            table_batch_size=1,
            ocr_batch_size=1,
            do_ocr=False,
            do_table_structure=False,
            generate_page_images=False,
            generate_picture_images=False,
            images_scale=0.5,
            queue_max_size=4,
        )
        converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
            }
        )
        try:
            result = converter.convert(file_path)
            dl_doc = result.document
            text = dl_doc.export_to_markdown()
        except (MemoryError, RuntimeError) as exc:
            # GPU ran out of memory – retry with non-threaded CPU pipeline
            # (sequential page processing = lowest possible memory footprint)
            print(f"CUDA extraction failed ({exc}), retrying on CPU (non-threaded)\u2026")
            cpu_options = PdfPipelineOptions(
                accelerator_options=AcceleratorOptions(
                    device=AcceleratorDevice.CPU,
                    num_threads=1,
                ),
                do_ocr=False,
                do_table_structure=False,
                generate_page_images=False,
                generate_picture_images=False,
                images_scale=0.5,
            )
            converter = DocumentConverter(
                format_options={
                    InputFormat.PDF: PdfFormatOption(pipeline_options=cpu_options)
                }
            )
            result = converter.convert(file_path)
            dl_doc = result.document
            text = dl_doc.export_to_markdown()
        finally:
            # Free GPU memory for later pipeline stages
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    elif ext == ".pdf" and PYPDF2_AVAILABLE:
        # Fallback: basic PyPDF2 extraction
        with open(file_path, "rb") as f:
            reader = PdfReader(f)
            text = " ".join(page.extract_text() or "" for page in reader.pages)

    if text:
        text = text.replace("\x00", "").replace("\0", "")
        return text, dl_doc
    return None, None


def chunk_text_to_files(text: str, output_dir: str, chunk_size: int = 100_000, book_title: str = "chunk") -> list[str]:
    """Split text into ~100k character chunk files named after the book."""
    chunks_dir = os.path.join(output_dir, "100k_chunks")
    os.makedirs(chunks_dir, exist_ok=True)

    # Sanitise title for use in filenames
    safe_title = "".join(c for c in book_title if c.isalnum() or c in " _-").strip()
    if not safe_title:
        safe_title = "chunk"

    created_files = []
    for i in range(0, len(text), chunk_size):
        chunk = text[i : i + chunk_size]
        chunk_file = os.path.join(chunks_dir, f"{safe_title}_{(i // chunk_size) + 1:03d}.txt")
        with open(chunk_file, "w", encoding="utf-8") as f:
            f.write(chunk)
        created_files.append(chunk_file)

    return created_files


def run_full_pipeline(file_path, output_base, on_progress=None, **extra_options):
    """
    Run the entire pipeline on a book file.
    on_progress(step, message) is called for UI updates.
    Returns a dict of result info.
    """
    results: Dict[str, Any] = {}

    def progress(step, msg):
        if on_progress:
            on_progress(step, msg)
        print(f"[{step}] {msg}")

    file_path_obj = Path(file_path)
    original_name = file_path_obj.stem

    # Create safe book name
    safe_name = original_name.split("_")[0].split("-")[0].strip()
    safe_name = "".join(c for c in safe_name if c.isalnum() or c == " ")[:50]

    # Open Notebook Client (if requested)
    on_client = None
    notebook_id = None
    if extra_options.get("push_to_on") and extra_options.get("on_client"):
        on_client = extra_options["on_client"]
        notebook_id = extra_options.get("notebook_id")
        source_prefix = extra_options.get("source_prefix", safe_name)

    # Create folder structure
    book_folder     = Path(output_base) / safe_name
    analysis_folder = book_folder / "analysis"
    text_analysis_f = analysis_folder / "text_analysis"
    viz_folder      = analysis_folder / "visualizations"

    for folder in (book_folder, analysis_folder, text_analysis_f, viz_folder):
        folder.mkdir(parents=True, exist_ok=True)

    # ── Step 1: Extract text ──
    progress("1/7", "Extracting text from book (GPU-accelerated Docling)...")
    text, dl_doc = extract_text_from_file(str(file_path_obj))
    if not text:
        raise Exception("Could not extract text from the file.")

    # Save plain text
    raw_text_file = book_folder / "raw_text.txt"
    with open(raw_text_file, "w", encoding="utf-8", errors="ignore") as f:
        f.write(text)
    results["raw_text"] = str(raw_text_file)
    results["char_count"] = len(text)

    # ── Step 2: Save Markdown & JSON exports ──
    progress("2/7", "Saving Markdown & JSON exports...")

    # Markdown export (preserves headings, structure, & formatting)
    md_file = book_folder / "raw_text.md"
    if dl_doc is not None:
        md_text = dl_doc.export_to_markdown()
    else:
        md_text = text
    with open(md_file, "w", encoding="utf-8") as f:
        f.write(md_text)
    results["markdown_file"] = str(md_file)

    # JSON export (full structured document for AI/RAG ingestion)
    json_file = book_folder / "raw_text.json"
    if dl_doc is not None:
        doc_dict = dl_doc.export_to_dict()
    else:
        doc_dict = {"text": text, "format": "plain", "source": str(file_path)}
    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(doc_dict, f, indent=2, ensure_ascii=False, default=str)
    results["json_file"] = str(json_file)

    # ── Step 3: Smart chunking for RAG ──
    progress("3/7", "Smart-chunking with Docling HybridChunker for RAG...")
    rag_dir = book_folder / "rag_chunks"
    rag_dir.mkdir(parents=True, exist_ok=True)

    if dl_doc is not None and DOCLING_AVAILABLE:
        chunker = HybridChunker(max_tokens=512)
        chunks = list(chunker.chunk(dl_doc=dl_doc))

        # Save each smart chunk as its own JSON file with metadata
        rag_manifest = []
        for i, chunk in enumerate(chunks):
            enriched_text = chunker.contextualize(chunk=chunk)
            # Serialize meta safely via Pydantic model_dump
            try:
                meta_dict = chunk.meta.model_dump() if hasattr(chunk.meta, 'model_dump') else {}
            except Exception:
                meta_dict = {}
            chunk_data = {
                "chunk_id": i,
                "text": chunk.text,
                "enriched_text": enriched_text,
                "meta": meta_dict,
            }
            chunk_path = rag_dir / f"chunk_{i:04d}.json"
            with open(chunk_path, "w", encoding="utf-8") as f:
                json.dump(chunk_data, f, indent=2, ensure_ascii=False, default=str)
            rag_manifest.append(chunk_data)

        # Save consolidated manifest
        manifest_path = rag_dir / "_manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump({
                "source": str(file_path_obj),
                "total_chunks": len(chunks),
                "max_tokens": 512,
                "chunker": "HybridChunker",
                "chunks": rag_manifest,
            }, f, indent=2, ensure_ascii=False, default=str)
        results["rag_chunks"] = len(chunks)
    else:
        # Fallback: simple character-based chunks as JSON
        fallback_chunks = []
        for i in range(0, len(text), 2000):
            chunk_text = text[i:i+2000]
            chunk_data = {"chunk_id": i // 2000, "text": chunk_text, "enriched_text": chunk_text, "meta": {}}
            chunk_path = rag_dir / f"chunk_{i // 2000:04d}.json"
            with open(chunk_path, "w", encoding="utf-8") as f:
                json.dump(chunk_data, f, indent=2, ensure_ascii=False)
            fallback_chunks.append(chunk_data)
        results["rag_chunks"] = len(fallback_chunks)

    # ── Step 4: Split into sentences ──
    progress("4/7", "Splitting into sentences with spaCy...")
    sentences_file = process_text_to_sentences(str(raw_text_file), str(book_folder))
    if not sentences_file or not Path(sentences_file).exists():
        raise Exception("Failed to create sentences file.")
    results["sentences_file"] = sentences_file

    with open(sentences_file, "r", encoding="utf-8") as f:
        sentences_data = json.load(f)
    results["sentence_count"] = len(sentences_data["sentences"])

    # ── Step 5: Text analysis ──
    progress("5/7", "Running text analysis (POS, sentiment, bigrams)...")
    analyze_text(sentences_file, str(analysis_folder))
    results["analysis_folder"] = str(analysis_folder)

    # ── Step 6: Extract questions ──
    progress("6/7", "Extracting questions...")
    questions = find_questions(sentences_data)
    base_name = Path(sentences_file).stem.replace("_sentences", "")
    questions_file = book_folder / f"{base_name}_questions.txt"
    save_questions_to_file(questions, str(questions_file))
    results["question_count"] = len(questions)

    # ── Step 7: Chunk into 100k files (use Docling markdown for cleaner output) ──
    progress("7/7", "Chunking text into 100k-character files...")
    chunk_files = chunk_text_to_files(md_text, str(book_folder), book_title=safe_name)
    results["chunk_count"] = len(chunk_files)

    # ── Step 8: Push to Open Notebook (Optional) ──
    if on_client and notebook_id:
        progress("8/8", f"Pushing {len(chunk_files)} chunks to Open Notebook...")
        for i, chunk_path in enumerate(chunk_files, 1):
            source_name = f"{source_prefix} {i:03d}"
            try:
                on_client.upload_source(notebook_id, chunk_path, name=source_name)
                progress("8/8", f"Uploaded chunk {i}/{len(chunk_files)} as '{source_name}'")
            except Exception as e:
                print(f"Error uploading chunk {i}: {e}")
                progress("8/8", f"Failed to upload chunk {i}: {str(e)}")

    results["book_folder"] = str(book_folder)
    return results


# ─── Desktop UI ──────────────────────────────────────────────────────────────

class BookBreakerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Book Breaker")
        self.root.geometry("720x820")
        self.root.configure(bg=BG_DARK)
        self.root.resizable(False, False)

        # Try to set icon
        icon_path = os.path.join(SCRIPT_DIR, "icon.ico")
        if os.path.exists(icon_path):
            try:
                self.root.iconbitmap(icon_path)
            except Exception:
                pass

        # Set default output dir
        self.output_dir = os.path.join(SCRIPT_DIR, "output")

        # UI Variables
        self.file_var = tk.StringVar(value="No file selected")
        self.output_var = tk.StringVar(value=self.output_dir)
        self.push_to_on_var = tk.BooleanVar(value=True)
        self.notebook_var = tk.StringVar(value="Select or type a notebook name...")
        self.prefix_var = tk.StringVar(value="")
        
        # Trace file selection to auto-set prefix
        self.file_var.trace_add("write", self._on_file_changed)
        
        # UI Elements (initialized in _build_ui)
        self.nb_dropdown: Optional[ttk.Combobox] = None
        self.run_btn: Optional[tk.Button] = None
        self.status_text: Optional[tk.Text] = None

        # Open Notebook State
        self.notebooks = []
        self.on_client = None

        self._build_ui()
        
        # Initial refresh
        self.root.after(500, self._refresh_notebooks)

    def _on_file_changed(self, *args):
        """Update prefix when a file is selected."""
        path = self.file_var.get()
        if path and path != "No file selected":
            # Extract title from filename (take before first underscore or dash)
            stem = Path(path).stem
            safe_name = stem.split("_")[0].split("-")[0].strip()
            self.prefix_var.set(safe_name)

    # ── Build the UI ──

    def _build_ui(self):
        # Title bar
        title_frame = tk.Frame(self.root, bg=BG_DARK)
        title_frame.pack(fill=tk.X, padx=30, pady=(25, 5))

        tk.Label(
            title_frame, text="📖", font=("Segoe UI Emoji", 28),
            bg=BG_DARK, fg=TEXT_LIGHT
        ).pack(side=tk.LEFT, padx=(0, 12))

        title_text = tk.Frame(title_frame, bg=BG_DARK)
        title_text.pack(side=tk.LEFT)
        tk.Label(
            title_text, text="Book Breaker", font=("Segoe UI", 22, "bold"),
            bg=BG_DARK, fg=TEXT_LIGHT
        ).pack(anchor=tk.W)
        tk.Label(
            title_text, text="Drop a book in. Get analysis out.", font=("Segoe UI", 10),
            bg=BG_DARK, fg=TEXT_DIM
        ).pack(anchor=tk.W)

        # ── Card: File Selection ──
        card = tk.Frame(self.root, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
        card.pack(fill=tk.X, padx=30, pady=(20, 10))

        tk.Label(
            card, text="SELECT BOOK FILE", font=("Segoe UI", 9, "bold"),
            bg=BG_CARD, fg=TEXT_DIM
        ).pack(anchor=tk.W, padx=20, pady=(16, 6))

        file_row = tk.Frame(card, bg=BG_CARD)
        file_row.pack(fill=tk.X, padx=20, pady=(0, 6))

        file_entry = tk.Entry(
            file_row, textvariable=self.file_var, font=("Segoe UI", 10),
            bg=BG_INPUT, fg=TEXT_LIGHT, insertbackground=TEXT_LIGHT,
            relief=tk.FLAT, bd=0
        )
        file_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=8, padx=(0, 10))

        browse_btn = tk.Button(
            file_row, text="Browse", font=("Segoe UI", 10, "bold"),
            bg=ACCENT, fg="white", relief=tk.FLAT, cursor="hand2",
            activebackground=ACCENT_HOVER, activeforeground="white",
            command=self._browse_file, padx=18, pady=4
        )
        browse_btn.pack(side=tk.RIGHT)

        # Supported formats label
        tk.Label(
            card, text="Supports PDF, EPUB, MOBI", font=("Segoe UI", 8),
            bg=BG_CARD, fg=TEXT_DIM
        ).pack(anchor=tk.W, padx=20, pady=(0, 14))

        # ── Card: Output Directory ──
        card2 = tk.Frame(self.root, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
        card2.pack(fill=tk.X, padx=30, pady=(0, 10))

        tk.Label(
            card2, text="OUTPUT DIRECTORY", font=("Segoe UI", 9, "bold"),
            bg=BG_CARD, fg=TEXT_DIM
        ).pack(anchor=tk.W, padx=20, pady=(14, 6))

        out_row = tk.Frame(card2, bg=BG_CARD)
        out_row.pack(fill=tk.X, padx=20, pady=(0, 14))

        out_entry = tk.Entry(
            out_row, textvariable=self.output_var, font=("Segoe UI", 10),
            bg=BG_INPUT, fg=TEXT_LIGHT, insertbackground=TEXT_LIGHT,
            relief=tk.FLAT, bd=0
        )
        out_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=8, padx=(0, 10))

        out_btn = tk.Button(
            out_row, text="Change", font=("Segoe UI", 10),
            bg=BG_INPUT, fg=TEXT_DIM, relief=tk.FLAT, cursor="hand2",
            activebackground=BORDER, activeforeground=TEXT_LIGHT,
            command=self._browse_output, padx=14, pady=4
        )
        out_btn.pack(side=tk.RIGHT)

        # ── Card: Open Notebook Integration ──
        on_card = tk.Frame(self.root, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
        on_card.pack(fill=tk.X, padx=30, pady=(0, 10))

        on_header = tk.Frame(on_card, bg=BG_CARD)
        on_header.pack(fill=tk.X, padx=20, pady=(14, 6))
        
        tk.Label(
            on_header, text="OPEN NOTEBOOK", font=("Segoe UI", 9, "bold"),
            bg=BG_CARD, fg=TEXT_DIM
        ).pack(side=tk.LEFT)

        tk.Checkbutton(
            on_header, text="Enable Push", variable=self.push_to_on_var,
            bg=BG_CARD, fg=TEXT_LIGHT, selectcolor=BG_DARK,
            activebackground=BG_CARD, activeforeground=TEXT_LIGHT,
            font=("Segoe UI", 9)
        ).pack(side=tk.RIGHT)

        # Notebook Selection Row
        nb_row = tk.Frame(on_card, bg=BG_CARD)
        nb_row.pack(fill=tk.X, padx=20, pady=(0, 14))

        self.nb_dropdown = ttk.Combobox(
            nb_row, textvariable=self.notebook_var, font=("Segoe UI", 10)
        )
        self.nb_dropdown.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5))

        create_nb_btn = tk.Button(
            nb_row, text="➕ New", font=("Segoe UI", 9, "bold"),
            bg=ACCENT, fg="white", relief=tk.FLAT, cursor="hand2",
            activebackground=ACCENT_HOVER, activeforeground="white",
            command=self._create_notebook, padx=8, pady=2
        )
        create_nb_btn.pack(side=tk.RIGHT, padx=(5, 0))

        refresh_btn = tk.Button(
            nb_row, text="🔄", font=("Segoe UI", 10),
            bg=BG_INPUT, fg=TEXT_DIM, relief=tk.FLAT, cursor="hand2",
            activebackground=BORDER, activeforeground=TEXT_LIGHT,
            command=self._refresh_notebooks, padx=8, pady=0
        )
        refresh_btn.pack(side=tk.RIGHT)

        # NB prefix row
        bottom_on_row = tk.Frame(on_card, bg=BG_CARD)
        bottom_on_row.pack(fill=tk.X, padx=20, pady=(0, 14))

        tk.Label(
            bottom_on_row, text="Prefix:", font=("Segoe UI", 9),
            bg=BG_CARD, fg=TEXT_DIM
        ).pack(side=tk.LEFT, padx=(0, 5))

        prefix_entry = tk.Entry(
            bottom_on_row, textvariable=self.prefix_var, font=("Segoe UI", 10),
            bg=BG_INPUT, fg=TEXT_LIGHT, relief=tk.FLAT, bd=0
        )
        prefix_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=4)

        # ── Run Button ──
        self.run_btn = tk.Button(
            self.root, text="▶  Run Full Analysis", font=("Segoe UI", 13, "bold"),
            bg=ACCENT, fg="white", relief=tk.FLAT, cursor="hand2",
            activebackground=ACCENT_HOVER, activeforeground="white",
            command=self._run_pipeline, pady=10
        )
        self.run_btn.pack(fill=tk.X, padx=30, pady=(10, 10))

        # ── Progress / Status Area ──
        status_card = tk.Frame(self.root, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
        status_card.pack(fill=tk.BOTH, expand=True, padx=30, pady=(0, 25))

        tk.Label(
            status_card, text="PIPELINE STATUS", font=("Segoe UI", 9, "bold"),
            bg=BG_CARD, fg=TEXT_DIM
        ).pack(anchor=tk.W, padx=20, pady=(14, 6))

        self.status_text = tk.Text(
            status_card, font=("Consolas", 9), bg=BG_INPUT, fg=TEXT_DIM,
            relief=tk.FLAT, bd=0, wrap=tk.WORD, state=tk.DISABLED,
            insertbackground=TEXT_LIGHT
        )
        self.status_text.pack(fill=tk.BOTH, expand=True, padx=20, pady=(0, 14))

        # Configure text tags for coloured output
        self.status_text.tag_configure("info", foreground=TEXT_LIGHT)
        self.status_text.tag_configure("success", foreground=SUCCESS)
        self.status_text.tag_configure("error", foreground=ERROR)
        self.status_text.tag_configure("step", foreground=ACCENT)

        self._log("Ready. Select a book file and click Run.", "info")

    # ── Helpers ──

    def _log(self, message, tag="info"):
        if self.status_text:
            self.status_text.configure(state=tk.NORMAL)
            self.status_text.insert(tk.END, message + "\n", tag)
            self.status_text.see(tk.END)
            self.status_text.configure(state=tk.DISABLED)

    def _clear_log(self):
        if self.status_text:
            self.status_text.configure(state=tk.NORMAL)
            self.status_text.delete("1.0", tk.END)
            self.status_text.configure(state=tk.DISABLED)

    def _browse_file(self):
        filetypes = (
            ("All supported", "*.pdf;*.epub;*.mobi"),
            ("PDF", "*.pdf"),
            ("EPUB", "*.epub"),
            ("MOBI", "*.mobi"),
        )
        filename = filedialog.askopenfilename(filetypes=filetypes)
        if filename:
            self.file_var.set(str(Path(filename)))

    def _browse_output(self):
        directory = filedialog.askdirectory()
        if directory:
            self.output_var.set(directory)

    def _refresh_notebooks(self):
        """Fetch notebook list from API."""
        self.on_client = OpenNotebookClient()
        
        self._log("Fetching notebooks from Open Notebook...", "info")
        try:
            self.notebooks = self.on_client.get_notebooks()
            # Handle both 'title' and 'name' as display keys
            titles = [nb.get('title', nb.get('name', nb.get('id', 'Untitled'))) for nb in self.notebooks]
            if self.nb_dropdown:
                self.nb_dropdown['values'] = titles
            if titles:
                self.notebook_var.set(titles[0])
                self._log(f"Successfully fetched {len(titles)} notebooks.", "success")
            else:
                self.notebook_var.set("No notebooks found.")
        except Exception as e:
            self._log(f"API Error: {e}", "error")
            self.notebook_var.set("Error fetching notebooks.")

    def _create_notebook(self):
        """Create a new notebook via a simple dialog."""
        dialog = tk.Toplevel(self.root)
        dialog.title("Create Notebook")
        dialog.geometry("380x140")
        dialog.configure(bg=BG_DARK)
        dialog.resizable(False, False)
        dialog.transient(self.root)
        dialog.grab_set()

        tk.Label(
            dialog, text="Notebook Name:", font=("Segoe UI", 10),
            bg=BG_DARK, fg=TEXT_LIGHT
        ).pack(pady=(15, 5))

        name_var = tk.StringVar()
        name_entry = tk.Entry(
            dialog, textvariable=name_var, font=("Segoe UI", 11),
            bg=BG_INPUT, fg=TEXT_LIGHT, insertbackground=TEXT_LIGHT,
            relief=tk.FLAT, bd=0
        )
        name_entry.pack(fill=tk.X, padx=25, ipady=6)
        name_entry.focus_set()

        def on_create():
            name = name_var.get().strip()
            if not name:
                return
            try:
                client = OpenNotebookClient()
                result = client.create_notebook(name)
                self._log(f"Created notebook: {name}", "success")
                dialog.destroy()
                self.root.after(200, self._refresh_notebooks)
                self.notebook_var.set(name)
            except Exception as e:
                self._log(f"Failed to create notebook: {e}", "error")

        tk.Button(
            dialog, text="Create", font=("Segoe UI", 10, "bold"),
            bg=ACCENT, fg="white", relief=tk.FLAT, cursor="hand2",
            activebackground=ACCENT_HOVER, activeforeground="white",
            command=on_create, padx=20, pady=4
        ).pack(pady=(12, 0))

        name_entry.bind("<Return>", lambda e: on_create())

    def _run_pipeline(self):
        file_path = self.file_var.get()
        if not file_path or file_path == "No file selected" or not os.path.exists(file_path):
            messagebox.showerror("Error", "Please select a valid book file first.")
            return

        if self.run_btn:
            self.run_btn.configure(state=tk.DISABLED, text="⏳  Processing...", bg=BORDER)
        self._clear_log()
        self._log("Starting full pipeline...", "step")

        # Run in a thread so the UI stays responsive
        thread = threading.Thread(target=self._pipeline_thread, args=(file_path,), daemon=True)
        thread.start()

    def _pipeline_thread(self, file_path):
        def on_progress(step, msg):
            self.root.after(0, lambda: self._log(f"[Step {step}] {msg}", "step"))

        try:
            # Prepare Open Notebook data if enabled
            push_to_on = self.push_to_on_var.get()
            notebook_id = None
            on_client = None
            if push_to_on:
                current_nb = self.notebook_var.get().strip()
                for nb in self.notebooks:
                    # Match against the same display name logic used in _refresh_notebooks
                    display_name = nb.get('title', nb.get('name', nb.get('id', 'Untitled')))
                    if display_name == current_nb:
                        notebook_id = nb['id']
                        break
                
                if not notebook_id and current_nb and current_nb != "Select or type a notebook name...":
                    on_progress("0/8", f"Creating notebook '{current_nb}' in Open Notebook...")
                    on_client = OpenNotebookClient()
                    try:
                        result = on_client.create_notebook(current_nb)
                        notebook_id = result.get('id')
                        on_progress("0/8", f"Created notebook '{current_nb}' ({notebook_id})")
                        self.root.after(0, lambda: self._refresh_notebooks())
                    except Exception as e:
                        on_progress("0/8", f"Failed to create notebook: {e}")
                        push_to_on = False
                elif notebook_id:
                    on_client = OpenNotebookClient()
                else:
                    self._log("Warning: No valid notebook selected. Skipping upload.", "error")
                    push_to_on = False

            results = run_full_pipeline(
                file_path=file_path,
                output_base=self.output_var.get(),
                on_progress=on_progress,
                # Pass additional info to the pipeline
                push_to_on=push_to_on,
                on_client=on_client,
                notebook_id=notebook_id,
                source_prefix=self.prefix_var.get()
            )

            # Show results
            self.root.after(0, lambda: self._show_results(results))

        except Exception as e:
            self.root.after(0, lambda: self._log(f"\n❌ Error: {e}", "error"))
            self.root.after(0, lambda: self.run_btn.configure(
                state=tk.NORMAL, text="▶  Run Full Analysis", bg=ACCENT
            )) if self.run_btn else None

    def _show_results(self, results):
        self._log("", "info")
        self._log("═" * 50, "success")
        self._log("✅  Pipeline Complete!", "success")
        self._log("═" * 50, "success")
        self._log(f"  📁 Output:      {results['book_folder']}", "info")
        self._log(f"  📝 Characters:  {results['char_count']:,}", "info")
        self._log(f"  📋 Sentences:   {results['sentence_count']:,}", "info")
        self._log(f"  ❓ Questions:   {results['question_count']}", "info")
        self._log(f"  📦 100k Chunks: {results['chunk_count']}", "info")

        if self.run_btn:
            self.run_btn.configure(state=tk.NORMAL, text="▶  Run Full Analysis", bg=ACCENT)

        # Ask to open output folder
        if messagebox.askyesno("Done!", f"Pipeline complete!\n\nOpen output folder?"):
            try:
                os.startfile(results["book_folder"])
            except Exception:
                pass


def main():
    root = tk.Tk()
    app = BookBreakerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
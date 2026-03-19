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

# Add script directory to path so imports work from shortcuts
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from text_processor import process_text_to_sentences
from text_analysis import analyze_text
from questions import find_questions, save_questions_to_file

# ── Docling (GPU-accelerated text extraction) ────────────────────────────────
try:
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
    from docling.datamodel.pipeline_options import ThreadedPdfPipelineOptions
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
    """Extract text using GPU-accelerated Docling, with PyPDF2 fallback.
    Returns (plain_text, docling_document_or_None).
    """
    if not os.path.exists(file_path):
        return None, None

    text = ""
    dl_doc = None

    if DOCLING_AVAILABLE:
        # GPU-accelerated pipeline (official RTX docs configuration)
        pipeline_options = ThreadedPdfPipelineOptions(
            accelerator_options=AcceleratorOptions(
                device=AcceleratorDevice.CUDA,
            ),
            layout_batch_size=16,
            table_batch_size=4,
            do_ocr=False,
            do_table_structure=False,
            generate_page_images=False,
            generate_picture_images=False,
        )
        converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
            }
        )
        result = converter.convert(file_path)
        dl_doc = result.document
        text = dl_doc.export_to_markdown()

    elif PYPDF2_AVAILABLE:
        # Fallback: basic PyPDF2 extraction
        ext = os.path.splitext(file_path)[1].lower()
        if ext == ".pdf":
            with open(file_path, "rb") as f:
                reader = PdfReader(f)
                text = " ".join(page.extract_text() or "" for page in reader.pages)

    if text:
        text = text.replace("\x00", "").replace("\0", "")
        return text, dl_doc
    return None, None


def chunk_text_to_files(text: str, output_dir: str, chunk_size: int = 100_000) -> list[str]:
    """Split raw text into ~100k character chunk files."""
    chunks_dir = os.path.join(output_dir, "100k_chunks")
    os.makedirs(chunks_dir, exist_ok=True)

    created_files = []
    for i in range(0, len(text), chunk_size):
        chunk = text[i : i + chunk_size]
        chunk_file = os.path.join(chunks_dir, f"chunk_{(i // chunk_size) + 1:03d}.txt")
        with open(chunk_file, "w", encoding="utf-8") as f:
            f.write(chunk)
        created_files.append(chunk_file)

    return created_files


def run_full_pipeline(file_path: str, output_base: str, on_progress=None):
    """
    Run the entire pipeline on a book file.
    on_progress(step, message) is called for UI updates.
    Returns a dict of result info.
    """
    results = {}

    def progress(step, msg):
        if on_progress:
            on_progress(step, msg)
        print(f"[{step}] {msg}")

    file_path = Path(file_path)
    original_name = file_path.stem

    # Create safe book name
    safe_name = original_name.split("_")[0].split("-")[0].strip()
    safe_name = "".join(c for c in safe_name if c.isalnum() or c == " ")[:50]

    # Create folder structure
    book_folder     = Path(output_base) / safe_name
    analysis_folder = book_folder / "analysis"
    text_analysis_f = analysis_folder / "text_analysis"
    viz_folder      = analysis_folder / "visualizations"

    for folder in (book_folder, analysis_folder, text_analysis_f, viz_folder):
        folder.mkdir(parents=True, exist_ok=True)

    # ── Step 1: Extract text ──
    progress("1/7", "Extracting text from book (GPU-accelerated Docling)...")
    text, dl_doc = extract_text_from_file(str(file_path))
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
                "source": str(file_path),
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

    # ── Step 7: Chunk into 100k files ──
    progress("7/7", "Chunking text into 100k-character files...")
    chunk_files = chunk_text_to_files(text, str(book_folder))
    results["chunk_count"] = len(chunk_files)

    results["book_folder"] = str(book_folder)
    return results


# ─── Desktop UI ──────────────────────────────────────────────────────────────

class BookBreakerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Book Breaker")
        self.root.geometry("720x580")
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

        self._build_ui()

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

        self.file_var = tk.StringVar(value="No file selected")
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

        self.output_var = tk.StringVar(value=self.output_dir)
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
        self.status_text.configure(state=tk.NORMAL)
        self.status_text.insert(tk.END, message + "\n", tag)
        self.status_text.see(tk.END)
        self.status_text.configure(state=tk.DISABLED)

    def _clear_log(self):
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

    def _run_pipeline(self):
        file_path = self.file_var.get()
        if not file_path or file_path == "No file selected" or not os.path.exists(file_path):
            messagebox.showerror("Error", "Please select a valid book file first.")
            return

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
            results = run_full_pipeline(
                file_path=file_path,
                output_base=self.output_var.get(),
                on_progress=on_progress,
            )

            # Show results
            self.root.after(0, lambda: self._show_results(results))

        except Exception as e:
            self.root.after(0, lambda: self._log(f"\n❌ Error: {e}", "error"))
            self.root.after(0, lambda: self.run_btn.configure(
                state=tk.NORMAL, text="▶  Run Full Analysis", bg=ACCENT
            ))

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
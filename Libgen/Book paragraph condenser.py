import json
import torch
from transformers import pipeline
import tkinter as tk
from tkinter import filedialog, messagebox
import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Suppress TF warnings

print(f"CUDA available: {torch.cuda.is_available()}")
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA version: {torch.version.cuda}")

def summarize_text(text, model="facebook/bart-large-xsum"):
    """Summarize text using BART."""
    try:
        # Print device being used
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {device}")
        
        if device == "cuda":
            print(f"GPU: {torch.cuda.get_device_name(0)}")
        else:
            print("WARNING: Running on CPU. This will be slower.")
        
        # Initialize the model with explicit device mapping
        summarizer = pipeline(
            "summarization", 
            model=model, 
            device=0 if device == "cuda" else -1,  # Explicitly set device ID
            torch_dtype=torch.float16 if device == "cuda" else torch.float32
        )
        
        # More aggressive input length calculation
        input_length = len(text.split())
        max_length = min(250, max(50, input_length // 3))  # Increased from 130
        min_length = min(50, max(20, input_length // 5))   # Adjusted ratio
        
        summary = summarizer(
            text,
            max_length=max_length,
            min_length=min_length,
            do_sample=False
        )[0]['summary_text']
        
        return summary.strip()
    except Exception as e:
        print(f"Error in summarization: {e}")
        return "error"

def generate_atomic_notes(input_file, output_file):
    """Generate atomic notes from input sentences"""
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
        sentences = data.get('sentences', [])
        if not isinstance(sentences, list):
            sentences = [sentences]
    
    atomic_notes = []
    chunk_size = 5  # 5 sentences per chunk
    
    # Change output file extension to .md
    output_file = output_file.replace('.json', '.md')
    
    for i in range(0, len(sentences), chunk_size):
        chunk = " ".join(sentences[i:i+chunk_size])
        print(f"Processing chunk {(i//chunk_size)+1}/{(len(sentences)+chunk_size-1)//chunk_size}")
        
        # Add overlap with previous chunk for context
        if i > 0:
            chunk = sentences[i-1] + " " + chunk
        
        try:
            summary = summarize_text(chunk)
            
            if summary != "error":
                atomic_notes.append(summary)
            
            # Write to markdown file as we go
            with open(output_file, 'w', encoding='utf-8') as f:
                # Write header
                f.write("# Summary Notes\n\n")
                
                # Write metadata
                f.write("## Metadata\n")
                f.write(f"- Model: bart-large-xsum\n")
                f.write(f"- Chunk size: {chunk_size} sentences\n")
                f.write(f"- Total chunks processed: {len(atomic_notes)}\n\n")
                
                # Write summaries
                f.write("## Notes\n\n")
                for idx, note in enumerate(atomic_notes, 1):
                    f.write(f"{idx}. {note}\n\n")
            
            print(f"Chunk {(i//chunk_size)+1} processed and saved.")
            
        except Exception as e:
            print(f"Error processing chunk {(i//chunk_size)+1}: {e}")
            continue
    
    print(f"\nGenerated {len(atomic_notes)} atomic notes")
    return atomic_notes

def select_input_file():
    file_path = filedialog.askopenfilename(
        title="Select Input File",
        filetypes=[("JSON Files", "*.json"), ("All Files", "*.*")]
    )
    input_entry.delete(0, tk.END)
    input_entry.insert(0, file_path)

def select_output_file():
    file_path = filedialog.asksaveasfilename(
        title="Select Output File",
        defaultextension=".md",
        filetypes=[("Markdown Files", "*.md"), ("All Files", "*.*")]
    )
    output_entry.delete(0, tk.END)
    output_entry.insert(0, file_path)

def start_generation():
    input_file = input_entry.get()
    output_file = output_entry.get()
    if not input_file or not output_file:
        messagebox.showwarning("Input Error", "Please select both input and output files.")
        return
    generate_atomic_notes(input_file, output_file)

if __name__ == "__main__":
    root = tk.Tk()
    root.title("Atomic Notes Generator")

    tk.Label(root, text="Input File:").grid(row=0, column=0, padx=10, pady=10)
    input_entry = tk.Entry(root, width=50)
    input_entry.grid(row=0, column=1, padx=10, pady=10)
    tk.Button(root, text="Browse", command=select_input_file).grid(row=0, column=2, padx=10, pady=10)

    tk.Label(root, text="Output File:").grid(row=1, column=0, padx=10, pady=10)
    output_entry = tk.Entry(root, width=50)
    output_entry.grid(row=1, column=1, padx=10, pady=10)
    tk.Button(root, text="Browse", command=select_output_file).grid(row=1, column=2, padx=10, pady=10)

    tk.Button(root, text="Generate Notes", command=start_generation).grid(row=2, column=0, columnspan=3, pady=20)

    root.mainloop()
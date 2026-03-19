import json
import time
import ollama
import tkinter as tk
from tkinter import filedialog, messagebox

def query_ollama(prompt, model="mannix/gemma2-9b-simpo:latest"):
    """Send a query to Ollama and return the response."""
    client = ollama.Client()
    
    try:
        response = client.generate(
            model=model,
            prompt=f"""
            Analyze if the following sentence is relevant and contains a learning material. (description, question, how to, etc)
            Respond with only 'relevant' or 'not relevant'.
            
            Sentence: {prompt}
            """,
            options={
                "num_ctx": 2500
            }
        )
        return response['response'].strip().lower()
    except Exception as e:
        print(f"Error querying Ollama: {e}")
        return "error"

def analyze_sentences(input_file, output_file):
    # Load JSON file
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception as e:
        print(f"Error reading input file: {e}")
        return

    # Filter out sentences with 6 or fewer words
    filtered_sentences = [sentence for sentence in data['sentences'] 
                         if len(sentence.split()) > 6]
    
    print(f"Filtered out {len(data['sentences']) - len(filtered_sentences)} short sentences")
    print(f"Analyzing {len(filtered_sentences)} remaining sentences...")

    relevant_sentences = []
    total_sentences = len(filtered_sentences)
    
    # Process each sentence
    for i, sentence in enumerate(filtered_sentences, 1):
        print(f"Processing sentence {i}/{total_sentences}", end='\r')
        
        # Query Ollama
        result = query_ollama(sentence)
        
        # If relevant, add to our list
        if result == "relevant":
            relevant_sentences.append(sentence)
            
        # Add a small delay to prevent overwhelming Ollama
        time.sleep(0.1)

    print("\nAnalysis complete!")
    
    # Save relevant sentences to new JSON file
    output_data = {"sentences": relevant_sentences}
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=4, ensure_ascii=False)
        print(f"Saved {len(relevant_sentences)} relevant sentences to {output_file}")
    except Exception as e:
        print(f"Error writing output file: {e}")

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
        defaultextension=".json",
        filetypes=[("JSON Files", "*.json"), ("All Files", "*.*")]
    )
    output_entry.delete(0, tk.END)
    output_entry.insert(0, file_path)

def start_analysis():
    input_file = input_entry.get()
    output_file = output_entry.get()
    if not input_file or not output_file:
        messagebox.showwarning("Input Error", "Please select both input and output files.")
        return
    analyze_sentences(input_file, output_file)

if __name__ == "__main__":
    root = tk.Tk()
    root.title("Sentence Relevancy Analyzer")

    tk.Label(root, text="Input File:").grid(row=0, column=0, padx=10, pady=10)
    input_entry = tk.Entry(root, width=50)
    input_entry.grid(row=0, column=1, padx=10, pady=10)
    tk.Button(root, text="Browse", command=select_input_file).grid(row=0, column=2, padx=10, pady=10)

    tk.Label(root, text="Output File:").grid(row=1, column=0, padx=10, pady=10)
    output_entry = tk.Entry(root, width=50)
    output_entry.grid(row=1, column=1, padx=10, pady=10)
    tk.Button(root, text="Browse", command=select_output_file).grid(row=1, column=2, padx=10, pady=10)

    tk.Button(root, text="Start Analysis", command=start_analysis).grid(row=2, column=0, columnspan=3, pady=20)

    root.mainloop()
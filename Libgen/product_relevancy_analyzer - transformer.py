import json
import time
import ollama
import pandas as pd
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, Text
import re  # Add this at the top with other imports
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM

def load_lexicon(lexicon_path):
    """Load and parse the Lexicon CSV into categorical dictionaries"""
    categories = {}
    current_category = None
    
    with open(lexicon_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            # Skip empty lines
            if not line:
                continue
                
            # Check for category headers
            if line.upper().endswith('S') and ',' not in line:  # Matches headers like "TOP NOUNS", "TOP VERBS", etc.
                current_category = line.split()[-1].lower()  # Extract category name
                categories[current_category] = []
            elif line and ',' in line and current_category:
                try:
                    word, count = line.split(',')
                    # Skip header rows and ensure we have valid data
                    if word.lower() not in ['word', 'count', 'metric', 'value'] and word.strip():
                        # Convert count to int, handle any conversion errors
                        try:
                            count_value = int(count.strip())
                            categories[current_category].append({
                                'word': word.strip(),
                                'count': count_value
                            })
                        except ValueError:
                            print(f"Skipping invalid count value for word '{word}': {count}")
                except ValueError:
                    print(f"Skipping malformed line: {line}")
                    
    return categories

def should_exclude_word(word):
    """Check if a word should be excluded from analysis"""
    # Define patterns to exclude
    patterns = [
        r'^\d+$',              # Numbers only
        r'.*\d+.*',            # Contains any numbers
        r'^[pb]$',             # Single letters p or b
        r'^calibre\d*',        # Words starting with calibre + optional numbers
        r'^_.*',               # Words starting with underscore
        r'^(li|span|href|id|html|epub|index\d*)$',  # Common HTML/technical terms
    ]
    
    return any(re.match(pattern, word.lower()) for pattern in patterns)

# Add to imports at top
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM

# ... existing code ...

def query_ollama(category, words, product_context, status_text, model="llama3.2"):
    """Analyze relevance of words in a category to the product/service"""
    try:
        root = status_text.master.master
        
        # Filter out unwanted words before analysis
        filtered_words = [
            word_data for word_data in words 
            if not should_exclude_word(word_data['word'])
        ]
        
        # Update status display
        status_text.delete(1.0, tk.END)
        status_text.insert(tk.END, f"CURRENT CATEGORY: {category.upper()}\n")
        status_text.insert(tk.END, f"Words before filtering: {len(words)}\n")
        status_text.insert(tk.END, f"Words after filtering: {len(filtered_words)}\n")
        status_text.insert(tk.END, "-"*50 + "\n\n")
        status_text.see(tk.END)
        root.update()
        
        # Initialize the transformer model
        try:
            status_text.insert(tk.END, "Loading transformer model...")
            status_text.see(tk.END)
            root.update()
            
            pipe = pipeline("text-generation", model="DISLab/SummLlama3.2-3B")
            
            status_text.delete("end-2c linestart", "end")
            status_text.insert(tk.END, "✓ Model loaded\n\n")
            status_text.see(tk.END)
            root.update()
        except Exception as e:
            status_text.delete(1.0, tk.END)
            status_text.insert(tk.END, f"❌ ERROR: Cannot load transformer model.\nError: {str(e)}\n")
            status_text.see(tk.END)
            root.update()
            return {}

        results = {}
        total_words = len(filtered_words)
        
        for i, word_data in enumerate(filtered_words, 1):
            word = word_data['word']
            count = word_data['count']
            
            # First prompt to check relevance
            relevance_prompt = f"""You are analyzing the {category} '{word}' (used {count} times) for its relevance to this specific product/service:

PRODUCT/SERVICE DESCRIPTION:
{product_context}

Answer ONLY 'true' or 'false' based on whether this word is relevant to the described product/service."""

            # Get relevance result using transformer
            response = pipe(relevance_prompt, max_length=100, num_return_sequences=1)[0]['generated_text']
            result = 'true' if 'true' in response.lower() else 'false'
            is_relevant = result == 'true'
            
            # If relevant, get explanation
            if is_relevant:
                explanation_prompt = f"""Explain in one brief sentence why the {category} word '{word}' is relevant to this product/service:

PRODUCT/SERVICE DESCRIPTION:
{product_context}

Answer in one concise sentence."""

                explanation = pipe(explanation_prompt, max_length=200, num_return_sequences=1)[0]['generated_text']
                explanation = explanation.strip().split('\n')[-1].strip()
                
                results[word] = {
                    'relevant': True,
                    'explanation': explanation
                }
                
                status_text.insert(tk.END, f"\n- '{word}': ✓ Relevant\n  Explanation: {explanation}")
            else:
                results[word] = {
                    'relevant': False,
                    'explanation': ''
                }
                status_text.insert(tk.END, f"\n- '{word}': × Not relevant")
            
            status_text.see(tk.END)
            root.update()
            
            time.sleep(0.5)
            
        return results
            
    except Exception as e:
        status_text.delete(1.0, tk.END)
        status_text.insert(tk.END, f"❌ Error: {str(e)}")
        status_text.see(tk.END)
        root.update()
        return {}
            
    except Exception as e:
        status_text.delete(1.0, tk.END)
        status_text.insert(tk.END, f"❌ Error: {str(e)}")
        status_text.see(tk.END)
        root.update()
        return {}

def save_results(results, output_path):
    """Save the analysis results to a CSV file"""
    with open(output_path, 'w', encoding='utf-8', newline='') as f:
        for category, words in results.items():
            # Write category header
            f.write(f"\n{category.upper()}\n")
            f.write("Word,Count,Explanation\n")
            
            # Filter to only include relevant words with explanations
            relevant_words = [
                word_data for word_data in words 
                if isinstance(word_data.get('relevant'), dict) and 
                word_data['relevant'].get('relevant') == True and 
                word_data['relevant'].get('explanation')
            ]
            
            # Debug print
            print(f"Category {category}: {len(words)} total words, {len(relevant_words)} relevant words")
            
            # Write only relevant words
            for word_data in relevant_words:
                word = word_data['word']
                count = word_data['count']
                explanation = word_data['relevant']['explanation']
                f.write(f"{word},{count},\"{explanation}\"\n")

def analyze_lexicon_relevance(lexicon_path, product_context, status_text):
    """Analyze the entire lexicon for product/service relevance"""
    try:
        status_text.delete(1.0, tk.END)
        status_text.insert(tk.END, "Loading lexicon...\n")
        status_text.see(tk.END)
        
        categories = load_lexicon(lexicon_path)
        results = {}
        
        # Skip certain categories
        skip_categories = ['analysis', 'sentiment', 'bigrams']
        for cat in skip_categories:
            categories.pop(cat, None)
        
        for category, words in categories.items():
            if not words:
                continue
                
            # Get relevance analysis
            relevance_data = query_ollama(
                category,
                words,
                product_context,
                status_text
            )
            
            # Store words with their relevance and explanation
            category_words = []
            for word_data in words:
                word = word_data['word']
                if word in relevance_data:
                    word_data['relevant'] = relevance_data[word]  # This includes both relevance and explanation
                    category_words.append(word_data)
            
            results[category] = category_words
            
            status_text.insert(tk.END, f"\nProcessed {category}: {len(category_words)} words\n")
            status_text.see(tk.END)
            time.sleep(1)
        
        return results
    except Exception as e:
        status_text.insert(tk.END, f"\nError in analysis: {str(e)}")
        return {}

def create_ui():
    root = tk.Tk()
    root.title("Product Relevancy Analyzer")
    root.geometry("800x600")

    # File selection frame
    file_frame = tk.LabelFrame(root, text="File Selection", padx=10, pady=10)
    file_frame.pack(fill="x", padx=10, pady=5)

    # Lexicon file selection
    tk.Label(file_frame, text="Lexicon File:").grid(row=0, column=0, padx=5, pady=5)
    lexicon_entry = tk.Entry(file_frame, width=50)
    lexicon_entry.grid(row=0, column=1, padx=5, pady=5)
    tk.Button(file_frame, text="Browse", command=lambda: browse_file(lexicon_entry)).grid(row=0, column=2, padx=5, pady=5)

    # Output file selection
    tk.Label(file_frame, text="Output File:").grid(row=1, column=0, padx=5, pady=5)
    output_entry = tk.Entry(file_frame, width=50)
    output_entry.grid(row=1, column=1, padx=5, pady=5)
    tk.Button(file_frame, text="Browse", command=lambda: save_file(output_entry)).grid(row=1, column=2, padx=5, pady=5)

    # Product context frame
    context_frame = tk.LabelFrame(root, text="Product/Service Description", padx=10, pady=10)
    context_frame.pack(fill="both", expand=True, padx=10, pady=5)

    context_text = Text(context_frame, height=10)
    context_text.pack(fill="both", expand=True)
    context_text.insert("1.0", "Describe your product or service here...\n\nExample:\nA real estate agency that specializes in luxury properties in the city center. We are a boutique agency that provides personalized service to our clients, ensuring they find the perfect home in the most desirable locations. We stand on negotiation and negotiation skills to get the best deal for our clients.")

    # Status frame
    status_frame = tk.LabelFrame(root, text="Status", padx=10, pady=10)
    status_frame.pack(fill="both", expand=True, padx=10, pady=5)

    status_text = Text(status_frame, height=10)
    status_text.pack(fill="both", expand=True)

    # Start button
    tk.Button(
        root, 
        text="Start Analysis", 
        command=lambda: start_analysis(
            lexicon_entry.get(), 
            output_entry.get(), 
            context_text.get("1.0", tk.END),
            status_text
        )
    ).pack(pady=10)

    return root

def browse_file(entry):
    filename = filedialog.askopenfilename(
        title="Select Lexicon File",
        filetypes=[("CSV Files", "*.csv"), ("All Files", "*.*")]
    )
    entry.delete(0, tk.END)
    entry.insert(0, filename)

def save_file(entry):
    filename = filedialog.asksaveasfilename(
        title="Select Output File",
        defaultextension=".csv",
        filetypes=[("CSV Files", "*.csv"), ("All Files", "*.*")]
    )
    entry.delete(0, tk.END)
    entry.insert(0, filename)

def start_analysis(lexicon_path, output_path, product_context, status_text):
    if not lexicon_path or not output_path:
        messagebox.showwarning("Input Error", "Please select both input and output files.")
        return
    
    try:
        status_text.delete(1.0, tk.END)  # Clear previous status
        status_text.insert(tk.END, "🚀 Starting Analysis\n")
        status_text.insert(tk.END, "="*50 + "\n")
        status_text.insert(tk.END, f"Input: {lexicon_path}\n")
        status_text.insert(tk.END, f"Output: {output_path}\n")
        status_text.insert(tk.END, "\nProduct Context:\n")
        status_text.insert(tk.END, f"{product_context}\n")
        status_text.insert(tk.END, "="*50 + "\n\n")
        status_text.see(tk.END)
        
        results = analyze_lexicon_relevance(lexicon_path, product_context, status_text)
        
        # Debug print before saving
        for category, words in results.items():
            relevant_count = sum(1 for w in words if w.get('relevant', {}).get('relevant') == True)
            print(f"Category {category}: {len(words)} total, {relevant_count} relevant")
        
        status_text.insert(tk.END, "\nSaving results...\n")
        save_results(results, output_path)
        
        status_text.insert(tk.END, f"\n✨ Analysis complete! Results saved to: {output_path}\n")
        status_text.insert(tk.END, "="*50 + "\n")
        status_text.see(tk.END)
        
        messagebox.showinfo("Success", "Analysis completed successfully!")
    except Exception as e:
        status_text.insert(tk.END, f"\n❌ Error: {str(e)}\n")
        status_text.see(tk.END)
        messagebox.showerror("Error", f"An error occurred: {str(e)}")

def main():
    root = create_ui()
    root.mainloop()

if __name__ == "__main__":
    main() 
import json
import time
import ollama

def query_ollama(prompt, model="llama3.2"):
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

if __name__ == "__main__":
    # Update the path to match your file location
    input_file = "C:/Users/Steven/Python School/Libgen/output/Rudolf Arnheim - Visual Thinking-University of California Press (2020)_raw_sentences.json"
    output_file = "C:/Users/Steven/Python School/Libgen/output/relevant_sentences.json"
    analyze_sentences(input_file, output_file)
import json
import spacy

# Load the JSON file with sentences
def load_json(file_path):
    with open(file_path, 'r', encoding='utf-8') as file:
        data = json.load(file)
    return data

# Load spaCy model for NLP processing
nlp = spacy.load('en_core_web_sm')

# Check if a sentence looks like a headline candidate
def is_headline_candidate(sentence):
    doc = nlp(sentence)
    
    # Check if the first token is an adverb or verb
    if doc[0].pos_ in {"ADV", "VERB"}:  # Check if first word is an adverb or verb
        return True
    
    # Simple heuristic: Check sentence length (headlines are usually short)
    if len(sentence) < 150:  # You can adjust this threshold
        return True

    # Check if sentence starts with a common headline keyword
    keywords = ["how", "why", "discover", "unlock", "achieve", "learn", "improve"]
    lower_sentence = sentence.lower()
    
    if any(lower_sentence.startswith(keyword) for keyword in keywords):
        return True
    
    return False

# Extract headline candidates
def extract_headline_candidates(sentences):
    headline_candidates = []
    for sentence in sentences:
        if is_headline_candidate(sentence):
            headline_candidates.append(sentence)
    return headline_candidates

# Save the extracted headlines to a text file
def save_headlines_to_file(headlines, output_file_path):
    with open(output_file_path, 'w', encoding='utf-8') as file:
        for i, headline in enumerate(headlines):
            file.write(f"Headline {i+1}: {headline}\n")

# Main function to process the JSON file and extract headline candidates
def process_file(file_path, output_file_path):
    sentences = load_json(file_path)
    
    # Extract potential headlines
    headline_candidates = extract_headline_candidates(sentences)
    
    # Save headlines to a file
    save_headlines_to_file(headline_candidates, output_file_path)
    
    return headline_candidates

def find_questions(sentences_data):
    questions = []
    for sentence in sentences_data['sentences']:
        if sentence.strip().endswith('?'):
            questions.append(sentence.strip())
    return questions

def save_questions_to_file(questions, output_file_path):
    with open(output_file_path, 'w', encoding='utf-8') as file:
        for i, question in enumerate(questions, 1):
            file.write(f"Question {i}: {question}\n")


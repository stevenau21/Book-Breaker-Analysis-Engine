import spacy
import json
import os
import csv
from textblob import TextBlob
from nltk import word_tokenize
from nltk.corpus import stopwords
from wordcloud import WordCloud
import matplotlib.pyplot as plt

# Download required NLTK data quietly
import nltk
for pkg in ['stopwords', 'punkt', 'punkt_tab']:
    nltk.download(pkg, quiet=True)

# Load the spaCy model (small English model)
nlp = spacy.load('en_core_web_sm')

# Get stop words
stop_words = set(stopwords.words('english'))

def create_word_cloud(word_freq, output_dir):
    """Create and save word cloud visualization"""
    try:
        # Create WordCloud object
        wordcloud = WordCloud(
            width=1600,
            height=800,
            background_color='white',
            max_words=100
        ).generate_from_frequencies(word_freq)
        
        # Save the word cloud
        plt.figure(figsize=(20,10))
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off')
        
        # Save to file
        output_file = os.path.join(output_dir, 'Lexicon_wordcloud.png')
        plt.savefig(output_file, bbox_inches='tight', dpi=300)
        plt.close()
        
        return output_file
        
    except Exception as e:
        print(f"Error creating word cloud: {e}")
        raise

def process_text_to_sentences(file_path, book_folder):
    print(f"Processing text from: {file_path}")
    
    # Try different encodings
    encodings = ['utf-8', 'latin-1', 'cp1252', 'ascii', 'utf-16']
    book_text = None
    
    for encoding in encodings:
        try:
            with open(file_path, 'r', encoding=encoding) as file:
                book_text = file.read()
                break
        except UnicodeDecodeError:
            continue
        except Exception as e:
            print(f"Error with {encoding} encoding: {e}")
            continue
    
    if book_text is None:
        # If all encodings fail, try binary mode
        try:
            with open(file_path, 'rb') as file:
                book_text = file.read().decode('utf-8', errors='ignore')
        except Exception as e:
            print(f"Failed to read file in binary mode: {e}")
            raise Exception("Could not read the file with any supported encoding")

    # Clean the text
    book_text = book_text.replace('\x00', '').replace('\0', '')
    book_text = ' '.join(book_text.split())

    # Process the text in chunks with spaCy to avoid OOM on very large books
    # We use a 100k character chunk size which is safe for most machines
    # spaCy has a max_length limit (usually 1,000,000). 
    # Let's adjust doc.max_length and use nlp.pipe for efficiency.
    nlp.max_length = max(len(book_text) + 100, 1000000)
    
    sentences = []
    chunks = []
    current_pos = 0
    target_chunk_size = 100000
    
    while current_pos < len(book_text):
        if len(book_text) - current_pos <= target_chunk_size:
            chunks.append(book_text[current_pos:])
            break
        
        # Find a safe break point (newline or space)
        break_pos = current_pos + target_chunk_size
        # Try to find a newline nearby to avoid splitting sentences in the middle
        newline_pos = book_text.find('\n', break_pos - 1000, break_pos + 1000)
        if newline_pos != -1:
            break_pos = newline_pos + 1
        else:
            # Fallback to space
            space_pos = book_text.find(' ', break_pos - 100, break_pos + 100)
            if space_pos != -1:
                break_pos = space_pos + 1
        
        chunks.append(book_text[current_pos:break_pos])
        current_pos = break_pos

    # Using nlp.pipe on a list of chunks is much more memory efficient
    for doc in nlp.pipe(chunks, batch_size=1, n_process=1):
        sentences.extend([sent.text.strip() for sent in doc.sents if sent.text.strip()])

    # Store sentences in a JSON format
    sentences_json = {'sentences': sentences}

    # Create the output file path
    input_filename = os.path.basename(file_path)
    book_title = os.path.splitext(input_filename)[0]  # Remove the file extension
    sentences_file_name = f"{book_title}_sentences.json"
    sentences_file_path = os.path.join(book_folder, sentences_file_name)
    
    # Save with error handling
    try:
        with open(sentences_file_path, 'w', encoding='utf-8', errors='ignore') as f:
            json.dump(sentences_json, f, ensure_ascii=False, indent=4)
    except Exception as e:
        print(f"Error saving sentences JSON: {e}")
        raise
    
    print(f"Successfully saved {len(sentences)} sentences to {sentences_file_path}")
    return sentences_file_path

def process_questions(file_path):
    questions = []
    with open(file_path, 'r') as file:
        for line in file:
            parts = line.strip().split('|')
            question_text = parts[0].split(': ', 1)[1].strip()
            marketing_status = parts[1].strip() if len(parts) > 1 else "Not Evaluated"
            questions.append({
                'text': question_text,
                'marketing_status': marketing_status
            })
    return questions

def analyze_text(sentences_file, output_dir):
    """Analyze text and create lexicon"""
    try:
        # Load sentences
        with open(sentences_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
            sentences = data['sentences']

        # Process words and create lexicon
        word_freq = {}
        for sentence in sentences:
            words = word_tokenize(sentence.lower())
            # Only include alphanumeric words that aren't stop words
            words = [word for word in words if word.isalnum() and word not in stop_words]
            
            for word in words:
                word_freq[word] = word_freq.get(word, 0) + 1

        # Create lexicon entries with sentiment
        lexicon = []
        for word, freq in word_freq.items():
            sentiment = TextBlob(word).sentiment
            lexicon.append([
                sentiment.polarity,
                sentiment.subjectivity,
                word,
                freq
            ])
        
        # Sort by frequency (descending)
        lexicon.sort(key=lambda x: x[3], reverse=True)

        # Delete existing file if it exists
        output_file = os.path.join(output_dir, 'Lexicon.csv')
        if os.path.exists(output_file):
            os.remove(output_file)

        # Write to new CSV file
        with open(output_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['polarity', 'subjectivity', 'word', 'frequency'])
            writer.writerows(lexicon)

        print(f"Created new lexicon with {len(lexicon)} entries")
        
        # Create word cloud
        create_word_cloud(word_freq, output_dir)
        
        return output_file

    except Exception as e:
        print(f"Error in analyze_text: {e}")
        raise

print("text_processor.py loaded")
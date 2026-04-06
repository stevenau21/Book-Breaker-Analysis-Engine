import json
import nltk
import csv
import pandas as pd
import re
import os
from pathlib import Path
from collections import Counter
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from textblob import TextBlob
from wordcloud import WordCloud
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import NMF

# Download required NLTK resources
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)
nltk.download('maxent_ne_chunker', quiet=True)
nltk.download('words', quiet=True)

# Load stop words
stop_words = set(stopwords.words('english'))
custom_stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'}
stop_words.update(custom_stop_words)

def preprocess_text(text):
    """Clean and normalize text"""
    # Convert to lowercase
    text = text.lower()
    # Remove special characters but keep apostrophes
    text = re.sub(r'[^\w\s\']', ' ', text)
    # Replace multiple spaces with single space
    text = re.sub(r'\s+', ' ', text)
    # Remove standalone apostrophes and normalize contractions
    text = re.sub(r'\s\'\s', ' ', text)
    text = re.sub(r'\'s\b', '', text)
    return text.strip()

def tag_pos(text):
    """Tag parts of speech in text"""
    tokens = word_tokenize(text)
    return nltk.pos_tag(tokens)

def count_pos_words(texts):
    """Count words by part of speech"""
    pos_counts = {
        'Noun': Counter(),
        'Verb': Counter(),
        'Adjective': Counter(),
        'Adverb': Counter()
    }
    
    pos_mapping = {
        'NN': 'Noun', 'NNS': 'Noun', 'NNP': 'Noun', 'NNPS': 'Noun',
        'VB': 'Verb', 'VBD': 'Verb', 'VBG': 'Verb', 'VBN': 'Verb', 'VBP': 'Verb', 'VBZ': 'Verb',
        'JJ': 'Adjective', 'JJR': 'Adjective', 'JJS': 'Adjective',
        'RB': 'Adverb', 'RBR': 'Adverb', 'RBS': 'Adverb'
    }
    
    # Track unique words
    word_tracking = {category: {} for category in pos_counts.keys()}
    
    for text in texts:
        cleaned_text = preprocess_text(text)
        tagged_text = tag_pos(cleaned_text)
        
        for word, tag in tagged_text:
            if tag in pos_mapping and word.lower() not in stop_words:
                pos_category = pos_mapping[tag]
                word_lower = word.lower()
                
                if word_lower not in word_tracking[pos_category]:
                    word_tracking[pos_category][word_lower] = 1
                else:
                    word_tracking[pos_category][word_lower] += 1
    
    # Convert tracking to Counters
    for category, words in word_tracking.items():
        pos_counts[category].update(words)
    
    return pos_counts

def extract_ngrams(texts, n=2):
    """Extract and count n-grams from texts"""
    vectorizer = CountVectorizer(ngram_range=(n, n), stop_words=list(stop_words))
    ngram_matrix = vectorizer.fit_transform(texts)
    feature_names = vectorizer.get_feature_names_out()
    counts = ngram_matrix.sum(axis=0).A1
    
    return pd.DataFrame({'Count': counts}, index=feature_names).sort_values(by='Count', ascending=False)

def analyze_sentiment(text):
    """Analyze sentiment using TextBlob"""
    blob = TextBlob(text)
    return {'polarity': blob.sentiment.polarity, 'subjectivity': blob.sentiment.subjectivity}

def generate_word_cloud(texts, save_path):
    """Generate and save word cloud"""
    combined_text = ' '.join(texts)
    wordcloud = WordCloud(
        width=1200, 
        height=800,
        background_color='white',
        stopwords=stop_words,
        max_words=200
    ).generate(combined_text)
    wordcloud.to_file(save_path)

def save_analysis_to_csv(analysis_data, output_path):
    """Save analysis results to CSV file"""
    with open(output_path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        
        # Write sentiment analysis
        writer.writerow(['SENTIMENT ANALYSIS'])
        writer.writerow(['Metric', 'Value'])
        writer.writerow(['Average Polarity', f"{analysis_data['sentiment']['polarity']:.3f}"])
        writer.writerow(['Average Subjectivity', f"{analysis_data['sentiment']['subjectivity']:.3f}"])
        writer.writerow([])
        
        # Write POS analysis
        for pos, counter in analysis_data['pos_counts'].items():
            if counter:
                writer.writerow([f'TOP {pos.upper()}S'])
                writer.writerow(['Word', 'Count'])
                for word, count in counter.most_common(200):  # Top 200 words
                    writer.writerow([word, count])
                writer.writerow([])
        
        # Write bigrams
        writer.writerow(['TOP BIGRAMS'])
        writer.writerow(['Bigram', 'Count'])
        for bigram, count in analysis_data['bigrams'].head(50).iterrows():
            writer.writerow([bigram, int(count['Count'])])

def analyze_text(file_path, analysis_folder):
    """Main analysis function"""
    # Setup paths
    analysis_folder = Path(analysis_folder)
    text_analysis_folder = analysis_folder / "text_analysis"
    visualization_folder = analysis_folder / "visualizations"
    
    # Create folders
    text_analysis_folder.mkdir(parents=True, exist_ok=True)
    visualization_folder.mkdir(parents=True, exist_ok=True)
    
    # Set output paths
    lexicon_path = text_analysis_folder / "Lexicon.csv"
    wordcloud_path = visualization_folder / "wordcloud.png"
    
    try:
        # Load and process text
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            texts = data.get('sentences', [])
        
        if not texts:
            raise ValueError("No text data found in file")
        
        # Perform analysis
        pos_counts = count_pos_words(texts)
        bigrams = extract_ngrams(texts, n=2)
        
        # Calculate average sentiment
        sentiments = [analyze_sentiment(text) for text in texts]
        avg_sentiment = {
            'polarity': sum(s['polarity'] for s in sentiments) / len(sentiments),
            'subjectivity': sum(s['subjectivity'] for s in sentiments) / len(sentiments)
        }
        
        # Compile analysis data
        analysis_data = {
            'sentiment': avg_sentiment,
            'pos_counts': pos_counts,
            'bigrams': bigrams
        }
        
        # Save results
        save_analysis_to_csv(analysis_data, lexicon_path)
        generate_word_cloud(texts, wordcloud_path)
        
        print(f"Analysis complete. Results saved to:")
        print(f"- Lexicon: {lexicon_path}")
        print(f"- Word Cloud: {wordcloud_path}")
        
        return lexicon_path
        
    except Exception as e:
        print(f"Error during analysis: {str(e)}")
        raise

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) != 3:
        print("Usage: python text_analysis.py <input_json_file> <output_folder>")
        print("Example: python text_analysis.py ./output/book/sentences.json ./output/book/analysis")
        sys.exit(1)
        
    input_file = sys.argv[1]
    output_folder = sys.argv[2]
    
    try:
        analyze_text(input_file, output_folder)
    except Exception as e:
        print(f"Error: {str(e)}")
from utils import (
    search_book_and_save_links,
    load_urls,
    download_book,
    convert_downloaded_book_to_text,
    json_file_path,
    sanitize_filename,
    search_book_and_get_links
)
from text_processor import process_text_to_sentences
import os

# Try to import text_processor, but don't raise an error if it's not found
try:
    from text_processor import process_text_to_sentences
    text_processor_available = True
except ImportError:
    text_processor_available = False
    print("text_processor.py not found. Text processing will be skipped.")

from bs4 import BeautifulSoup
import requests

def get_book_urls(book_title):
    """Returns a list of URLs for the given book title without downloading."""
    print(f"Searching for book: {book_title}")
    urls = search_book_and_get_links(book_title)  # We'll need to create this function
    
    if not urls:
        raise Exception(f"No valid links found for the book '{book_title}'.")
    
    valid_urls = [url for url in urls if url.startswith('http')]
    if not valid_urls:
        raise Exception(f"No valid URLs found for the book '{book_title}'.")
        
    return valid_urls

# You can remove or comment out the search_and_download_book function if you won't be using it

print("book_analyzer.py loaded")
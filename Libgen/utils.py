import os
import json
import requests
import re
import nltk
import pandas as pd
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from collections import Counter
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import NMF
from textblob import TextBlob
from wordcloud import WordCloud
from PyPDF2 import PdfReader
import mobi
import html2text
from ebooklib import epub
from bs4 import BeautifulSoup
import time
import random
import shutil
from webdriver_manager.chrome import ChromeDriverManager
from selenium.common.exceptions import TimeoutException, NoSuchElementException

# Define paths and global variables
import os

def find_downloads_folder(base_path):
    for item in os.listdir(base_path):
        if item.lower() == 'downloads':
            return os.path.join(base_path, item)
    return None  # If no 'downloads' folder is found

# Example usage
user_home = os.path.expanduser('~')
download_directory = find_downloads_folder(user_home)

if download_directory is None:
    print("Downloads folder not found. Using default path.")
    download_directory = os.path.join(user_home, 'Downloads')

print(f"Using download directory: {download_directory}")
json_file_path = os.path.join(download_directory, 'book_links.json')

# Ensure the download directory exists
os.makedirs(download_directory, exist_ok=True)

# Download required NLTK resources
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('averaged_perceptron_tagger')
nltk.download('maxent_ne_chunker')
nltk.download('words')

# Load stop words
stop_words = set(stopwords.words('english'))
custom_stop_words = set([
    # ... (include your custom stop words here)
])
stop_words.update(custom_stop_words)

# Utility functions
def save_links_to_json(book_title, links):
    data = {"book_title": book_title, "links": links}
    with open(json_file_path, 'w') as outfile:
        json.dump(data, outfile, indent=4)
    print(f"Links saved to {json_file_path}")

def load_urls(json_file_path):
    if not os.path.exists(json_file_path):
        return []
    with open(json_file_path, 'r') as file:
        data = json.load(file)
    # Return all links except the first one
    return data.get('links', [])[1:]

def sanitize_filename(title):
    return re.sub(r'[\\/:*?"<>|]', '', title)[:100]

def is_valid_book_format(response):
    content_type = response.headers.get('Content-Type', '').lower()
    return any(fmt in content_type for fmt in ['application/pdf', 'application/epub+zip', 'application/x-mobipocket-ebook'])

def get_file_extension(response):
    content_type = response.headers.get('Content-Type', '').lower()
    if 'application/pdf' in content_type:
        return '.pdf'
    elif 'application/epub+zip' in content_type:
        return '.epub'
    elif 'application/x-mobipocket-ebook' in content_type:
        return '.mobi'
    else:
        return ''

def search_book_and_save_links(book_title):
    chrome_options = Options()
    chrome_options.add_argument("--headless")
    chrome_options.add_argument("--window-size=1920,1080")
    chrome_options.add_argument("--start-minimized")
    chrome_options.add_argument('--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36')
    
    driver = webdriver.Chrome(service=Service(ChromeDriverManager().install()), options=chrome_options)

    try:
        # Explicitly use the .is domain
        base_url = 'https://libgen.is/'
        driver.get(base_url)
        print(f"Navigated to: {base_url}")
        
        # Force the URL to use .is domain if it redirects
        current_url = driver.current_url
        if 'libgen.li' in current_url:
            driver.get(base_url)
            print("Redirecting back to libgen.is")
        
        # Rest of the search logic
        search_input = WebDriverWait(driver, 10).until(
            EC.presence_of_element_located((By.NAME, 'req'))
        )
        search_input.clear()
        search_input.send_keys(book_title)
        search_input.send_keys(Keys.RETURN)

        # Wait for results table
        WebDriverWait(driver, 10).until(
            EC.presence_of_element_located((By.CSS_SELECTOR, 'table.c'))
        )

        # Get all download links
        links = []
        rows = driver.find_elements(By.CSS_SELECTOR, 'table.c tr:not(:first-child)')
        
        for row in rows:
            try:
                # Get the mirrors columns (usually the last few columns)
                mirror_links = row.find_elements(By.CSS_SELECTOR, 'td:nth-last-child(-n+3) a')
                for link in mirror_links:
                    url = link.get_attribute('href')
                    # Replace any .li domains with .is
                    if url:
                        url = url.replace('libgen.li', 'libgen.is')
                        if 'library.lol' in url or 'libgen.is' in url:
                            links.append(url)
                            print(f"Found download link: {url}")
            except Exception as e:
                print(f"Error processing row: {str(e)}")
                continue

        if links:
            print(f"Found {len(links)} download links")
            save_links_to_json(book_title, links)
        else:
            print("No download links found")
            print("Page source:", driver.page_source)

    except Exception as e:
        print(f"Error during search: {str(e)}")
        print("Page source:", driver.page_source)
        raise
    finally:
        driver.quit()

def download_book(book_url, book_title, book_folder):
    chrome_options = Options()
    chrome_options.add_argument("--headless")  # Run in headless mode (no GUI)
    chrome_options.add_argument("--window-size=1920,1080")  # Set window size
    chrome_options.add_argument("--start-minimized")  # Start minimized
    prefs = {'download.default_directory': book_folder}  # Use book_folder here
    chrome_options.add_experimental_option('prefs', prefs)
    
    driver = webdriver.Chrome(service=Service(ChromeDriverManager().install()), options=chrome_options)

    try:
        driver.get(book_url)
        print(f"Navigated to: {book_url}")

        book_title = sanitize_filename(book_title)
        
        selectors = ['h2:nth-child(1) a'] + [f'li:nth-child({i}) a' for i in range(1, 5)]
        
        print(f"Searching for files containing '{book_title}' in {book_folder}")
        
        for selector in selectors:
            try:
                download_button = WebDriverWait(driver, 15).until(
                    EC.element_to_be_clickable((By.CSS_SELECTOR, selector))
                )
                download_button.click()
                
                # Wait for download to complete
                max_wait_time = 300  # 5 minutes
                start_time = time.time()
                while time.time() - start_time < max_wait_time:
                    downloaded_files = [f for f in os.listdir(book_folder) 
                                        if book_title.lower() in f.lower() and 
                                        f.lower().endswith(('.pdf', '.epub', '.mobi')) and 
                                        not f.endswith('.crdownload')]
                    print(f"Files found: {downloaded_files}")
                    if downloaded_files:
                        file_name = os.path.join(book_folder, downloaded_files[0])
                        print(f"Book downloaded as: {file_name}")
                        return file_name
                    time.sleep(5)
                
                print("Download timed out")
                break  # Exit the loop if download times out
            
            except (TimeoutException, NoSuchElementException) as e:
                print(f"Selector {selector} failed. Error: {e}")
        
        print(f"All download attempts failed for URL: {book_url}")
        return None

    finally:
        driver.quit()

def download_books(book_urls, book_title):
    for url in book_urls:
        result = download_book(url, book_title)
        if result:
            print(f"Successfully downloaded from {url}")
            return result  # Stop after first successful download
    print("Failed to download from any URL")
    return None

# Main execution
def search_and_download_book(book_title):
    search_book_and_save_links(book_title)
    book_urls = load_urls(json_file_path)
    downloaded_file = download_books(book_urls, book_title)
    if downloaded_file:
        print(f"Book successfully downloaded: {downloaded_file}")
        return downloaded_file
    else:
        print("Failed to download the book.")
        return None

def convert_mobi_to_txt(file_path):
    book = mobi.read(file_path)
    html_content = book.main
    text_maker = html2text.HTML2Text()
    text_maker.ignore_links = True
    return text_maker.handle(html_content)

def convert_epub_to_txt(file_path):
    book = epub.read_epub(file_path)
    text = []
    for item in book.get_items():
        if isinstance(item, epub.EpubHtml):
            content = item.get_content()
            soup = BeautifulSoup(content, 'html.parser')
            text.append(soup.get_text())
    return '\n'.join(text)

def convert_pdf_to_txt(file_path):
    reader = PdfReader(file_path)
    text = []
    for page in reader.pages:
        text.append(page.extract_text())
    return '\n'.join(text)

def save_txt_content(downloaded_file_path, txt_content):
    txt_file_path = os.path.splitext(downloaded_file_path)[0] + ".txt"
    with open(txt_file_path, 'w', encoding='utf-8') as txt_file:
        txt_file.write(txt_content)
    print(f"Text content saved to: {txt_file_path}")

def convert_downloaded_book_to_text(downloaded_file_path, book_folder):
    if not downloaded_file_path or not os.path.exists(downloaded_file_path):
        print("No valid file to convert.")
        return
    print(f"Converting file: {downloaded_file_path}")
    try:
        if downloaded_file_path.endswith(".mobi"):
            print("Converting MOBI to TXT")
            txt_content = convert_mobi_to_txt(downloaded_file_path)
        elif downloaded_file_path.endswith(".epub"):
            print("Converting EPUB to TXT")
            txt_content = convert_epub_to_txt(downloaded_file_path)
        elif downloaded_file_path.endswith(".pdf"):
            print("Converting PDF to TXT")
            txt_content = convert_pdf_to_txt(downloaded_file_path)
        else:
            raise ValueError("Unsupported file format.")
        
        txt_file_name = os.path.splitext(os.path.basename(downloaded_file_path))[0] + ".txt"
        txt_file_path = os.path.join(book_folder, txt_file_name)
        with open(txt_file_path, 'w', encoding='utf-8') as f:
            f.write(txt_content)
        
        print(f"Text content saved to: {txt_file_path}")
        return txt_file_path
    except Exception as e:
        print(f"Error converting {downloaded_file_path} to text: {str(e)}")
        raise

def list_text_files(directory):
    return [f for f in os.listdir(directory) if f.endswith('.txt')]

def select_text_file(files):
    print("Select a text file to analyze:")
    for idx, file in enumerate(files):
        print(f"{idx + 1}. {file}")
    choice = int(input("Enter the number of the file: ")) - 1
    return files[choice]

def download_with_retry(url, max_retries=5):
    for attempt in range(max_retries):
        try:
            response = requests.get(url, stream=True, timeout=30)
            response.raise_for_status()
            return response
        except requests.RequestException as e:
            print(f"Attempt {attempt + 1} failed. Error: {str(e)}")
            if attempt < max_retries - 1:
                sleep_time = (2 ** attempt) + random.random()
                print(f"Retrying in {sleep_time:.2f} seconds...")
                time.sleep(sleep_time)
            else:
                print("Max retries reached. Download failed.")
                return None

def move_file_to_folder(file_path, destination_folder):
    try:
        shutil.move(file_path, destination_folder)
        print(f"Moved {file_path} to {destination_folder}")
    except Exception as e:
        print(f"Error moving file {file_path}: {str(e)}")

def search_book_and_get_links(book_title):
    """Searches for a book and returns a list of download URLs without saving to JSON."""
    base_url = "https://libgen.is/search.php"
    params = {
        'req': book_title,
        'lg_topic': 'libgen',
        'open': 0,
        'view': 'simple',
        'res': 100,
        'phrase': 1,
        'column': 'def'
    }
    
    try:
        response = requests.get(base_url, params=params)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # Find all download links
        urls = []
        for row in soup.select('tr[valign="top"]'):
            links = row.select('td a[href^="http"]')
            for link in links:
                url = link['href']
                if any(ext in url.lower() for ext in ['.epub', '.pdf', '.mobi']):
                    urls.append(url)
        
        return urls
    
    except requests.exceptions.RequestException as e:
        print(f"Error searching for book: {e}")
        return []

def get_book_urls(book_title):
    """Returns a list of URLs for the given book title without downloading."""
    print(f"Searching for book: {book_title}")
    urls = search_book_and_get_links(book_title)
    
    if not urls:
        raise Exception(f"No valid links found for the book '{book_title}'.")
    
    valid_urls = [url for url in urls if url.startswith('http')]
    if not valid_urls:
        raise Exception(f"No valid URLs found for the book '{book_title}'.")
        
    return valid_urls

# Main execution
if __name__ == "__main__":
    book_title = "Your Book Title"
    urls = get_book_urls(book_title)
    for url in urls:
        print(f"Download URL: {url}")
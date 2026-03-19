import sys
import os
sys.path.insert(0, os.path.abspath('.'))
from book_ui import run_full_pipeline

pdf_path = r'C:\Users\steve\Downloads\Thriving at the Edge of Chaos - Managing Projects As Complex -- Jonathan Sapir (Author) -- ( WeLib.org ).pdf'
output_dir = r'C:\Users\steve\Documents\Python School\2_Operational_Support\Book_Breaker_and_Analysis_Engine\Libgen\output'

print(f'Running pipeline on: {pdf_path}')
try:
    results = run_full_pipeline(pdf_path, output_dir)
    print('\n--- Pipeline finished successfully! ---')
    for k, v in results.items():
        print(f'{k}: {v}')
except Exception as e:
    print(f'\n--- Error running pipeline ---')
    print(str(e))

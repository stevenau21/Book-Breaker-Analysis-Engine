import requests
import os
import logging

class OpenNotebookClient:
    def __init__(self, base_url="http://localhost:5055", password=None):
        self.base_url = base_url.rstrip("/")
        self.password = password
        self.headers = {}
        if password:
            self.headers["Authorization"] = f"Bearer {password}"
        elif os.environ.get("OPEN_NOTEBOOK_PASSWORD"):
            self.headers["Authorization"] = f"Bearer {os.environ['OPEN_NOTEBOOK_PASSWORD']}"
        
        self.logger = logging.getLogger("OpenNotebookClient")

    def get_notebooks(self):
        """Fetch list of notebooks."""
        url = f"{self.base_url}/api/notebooks"
        try:
            response = requests.get(url, headers=self.headers)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            self.logger.error(f"Failed to fetch notebooks: {e}")
            raise

    def create_notebook(self, title, description=""):
        """Create a new notebook."""
        url = f"{self.base_url}/api/notebooks"
        payload = {
            "title": title,
            "description": description
        }
        try:
            response = requests.post(url, json=payload, headers=self.headers)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            self.logger.error(f"Failed to create notebook: {e}")
            raise

    def upload_source(self, notebook_id, file_path, name=None):
        """Upload a file as a source to a specific notebook."""
        url = f"{self.base_url}/api/sources"
        
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Source file not found: {file_path}")

        # If a custom name is provided, we use it for the display name in the API if supported,
        # or we just rely on the filename. 
        # Most APIs take a 'name' field in multipart/form-data.
        files = {
            'file': (name or os.path.basename(file_path), open(file_path, 'rb'), 'text/plain')
        }
        data = {
            'type': 'upload',
            'notebook_id': notebook_id,
            'title': name  # must match SourceCreate.title field
        }

        try:
            response = requests.post(url, data=data, files=files, headers=self.headers)
            response.raise_for_status()
            return response.json()
        finally:
            files['file'][1].close()

if __name__ == "__main__":
    # Quick test
    client = OpenNotebookClient(password="Lawof1!!")
    try:
        notebooks = client.get_notebooks()
        print(f"Connected! Found {len(notebooks)} notebooks.")
        for nb in notebooks:
            print(f"- {nb.get('title')} ({nb.get('id')})")
    except Exception as e:
        print(f"Error: {e}")

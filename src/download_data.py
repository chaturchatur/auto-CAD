import os
import requests
from tqdm import tqdm
import py7zr

# Dataset Shard URL
DATASET_URL = "https://fusion-360-gallery-dataset.s3-us-west-2.amazonaws.com/assembly/a1.0.0/a1.0.0_04.7z"
DOWNLOAD_DIR = "data"
ARCHIVE_NAME = os.path.join(DOWNLOAD_DIR, "a1.0.0_04.7z")

def download_file(url, filename):
    if os.path.exists(filename):
        print(f"{filename} already exists. Skipping download.")
        return

    print(f"Downloading {url} to {filename}...")
    response = requests.get(url, stream=True)
    total_size_in_bytes = int(response.headers.get('content-length', 0))
    block_size = 1024 # 1 Kibibyte
    progress_bar = tqdm(total=total_size_in_bytes, unit='iB', unit_scale=True)
    
    with open(filename, 'wb') as file:
        for data in response.iter_content(block_size):
            progress_bar.update(len(data))
            file.write(data)
    progress_bar.close()
    if total_size_in_bytes != 0 and progress_bar.n != total_size_in_bytes:
        print("ERROR, something went wrong")
    else:
        print(f"Downloaded {filename}")

def extract_file(archive_path, extract_to):
    print(f"Extracting {archive_path} to {extract_to}...")
    try:
        with py7zr.SevenZipFile(archive_path, 'r') as archive:
            archive.extractall(path=extract_to)
        print("Extraction complete.")
    except Exception as e:
        print(f"Failed to extract {archive_path}: {e}")

if __name__ == "__main__":
    if not os.path.exists(DOWNLOAD_DIR):
        os.makedirs(DOWNLOAD_DIR)
        
    download_file(DATASET_URL, ARCHIVE_NAME)
    extract_file(ARCHIVE_NAME, DOWNLOAD_DIR)

import os
import requests
import tarfile
from tqdm import tqdm

CIFAR_C_URL = "https://zenodo.org/record/2535967/files/CIFAR-10-C.tar?download=1"
DEST_DIR = "./data"

def download_and_extract_cifar_c():
    if not os.path.exists(DEST_DIR):
        os.makedirs(DEST_DIR)
    
    tar_path = os.path.join(DEST_DIR, "CIFAR-10-C.tar")
    
    # Check if already extracted
    if os.path.exists(os.path.join(DEST_DIR, "CIFAR-10-C")):
        print("CIFAR-10-C already exists.")
        return

    # Download
    print(f"Downloading CIFAR-10-C from {CIFAR_C_URL}...")
    response = requests.get(CIFAR_C_URL, stream=True)
    total_size_in_bytes = int(response.headers.get('content-length', 0))
    block_size = 1024 # 1 Kibibyte
    progress_bar = tqdm(total=total_size_in_bytes, unit='iB', unit_scale=True)
    
    with open(tar_path, 'wb') as file:
        for data in response.iter_content(block_size):
            progress_bar.update(len(data))
            file.write(data)
    progress_bar.close()
    
    if total_size_in_bytes != 0 and progress_bar.n != total_size_in_bytes:
        print("ERROR, something went wrong")
        return

    # Extract
    print("Extracting...")
    with tarfile.open(tar_path) as tar:
        tar.extractall(path=DEST_DIR)
    
    # Cleanup
    os.remove(tar_path)
    print("Done!")

if __name__ == "__main__":
    download_and_extract_cifar_c()

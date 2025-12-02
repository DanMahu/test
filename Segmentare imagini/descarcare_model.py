from huggingface_hub import snapshot_download
import os

# Numele depozitului Hugging Face
REPO_ID = "openmmlab/upernet-swin-large"
# Directorul local unde vrei să salvezi fișierele
LOCAL_DIR = "./upernet_swin_large_local"

# Creează directorul dacă nu există
os.makedirs(LOCAL_DIR, exist_ok=True)

print(f"Începe descărcarea fișierelor din '{REPO_ID}' în '{LOCAL_DIR}'...")

# Funcția snapshot_download descarcă toate fișierele dintr-un depozit
# și le salvează într-un director local
local_path = snapshot_download(
    repo_id=REPO_ID, 
    local_dir=LOCAL_DIR,
    allow_patterns=["*.json", "*.bin", "*.yaml"] # Fișierele de care este nevoie (se poate de schimbat)
)

print(f"\nDescărcare finalizată! Fișierele sunt salvate în: {local_path}")
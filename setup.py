"""First-time setup. Run by SETUP.bat / setup.sh."""
import io, os, shutil, subprocess, sys, urllib.request, zipfile
ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
if not (3, 10) <= sys.version_info[:2] <= (3, 12):
    sys.exit("Please install Python 3.10, 3.11 or 3.12 (64-bit), then run setup again.")
try:
    name = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip()
except Exception:
    name = ""
cpu = not name
print("GPU:", name or "none found, installing CPU Lite mode")

win = os.name == "nt"
if not os.path.exists("venv"):
    subprocess.check_call([sys.executable, "-m", "venv", "venv"])
py = os.path.join(ROOT, "venv", "Scripts" if win else "bin", "python.exe" if win else "python")
pip = lambda *a: subprocess.check_call([py, "-m", "pip", "install", *a], env={**os.environ, "SAM2_BUILD_CUDA": "0"})

new = "RTX 50" in name
torch, vision, cuda = ("2.7.1", "0.22.1", "cu128") if new else ("2.5.1", "0.20.1", "cpu" if cpu else "cu121")
pip("--upgrade", "pip", "setuptools", "wheel")
pip(f"torch=={torch}", f"torchvision=={vision}", "--index-url", f"https://download.pytorch.org/whl/{cuda}")
pip("-r", "requirements.txt")
pip("--no-build-isolation", "https://github.com/facebookresearch/sam2/archive/refs/heads/main.zip")

if not cpu and not os.path.exists("ProPainter/inference_propainter.py"):
    print("Downloading ProPainter...")
    data = urllib.request.urlopen("https://github.com/sczhou/ProPainter/archive/refs/heads/main.zip").read()
    zipfile.ZipFile(io.BytesIO(data)).extractall(".")
    shutil.rmtree("ProPainter", ignore_errors=True)
    os.rename("ProPainter-main", "ProPainter")

def get(url, path):
    if os.path.exists(path):
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print("Downloading", os.path.basename(path))
    urllib.request.urlretrieve(url, path + ".part")
    os.replace(path + ".part", path)

SAM = "https://dl.fbaipublicfiles.com/segment_anything_2/092824/"
if cpu:
    get(SAM + "sam2.1_hiera_tiny.pt", "models/sam2.1_hiera_tiny.pt")
else:
    get(SAM + "sam2.1_hiera_base_plus.pt", "models/sam2.1_hiera_base_plus.pt")
    for f in ("raft-things.pth", "recurrent_flow_completion.pth", "ProPainter.pth"):
        get(f"https://github.com/sczhou/ProPainter/releases/download/v0.1.0/{f}", f"ProPainter/weights/{f}")
check = "import torch,sam2" + ("" if cpu else "; assert torch.cuda.is_available(), 'CUDA not available'")
subprocess.check_call([py, "-c", check])
open("venv/.ready", "w").close()
print("\nSetup complete.")

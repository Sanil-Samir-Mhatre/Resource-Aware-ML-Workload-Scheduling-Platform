"""Launch the local API and Streamlit dashboard."""
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

def main():
    root = Path(__file__).resolve().parent
    env = os.environ.copy()
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    api = subprocess.Popen([sys.executable, "-m", "uvicorn", "api.main:app", "--host", "127.0.0.1",
                            "--port", "8000"], cwd=root, env=env, creationflags=flags)
    try:
        for _ in range(100):
            if api.poll() is not None:
                raise RuntimeError("API exited. Check whether port 8000 is already in use.")
            try:
                req = urllib.request.Request("http://127.0.0.1:8000/policies",
                    headers={"Authorization": "Bearer " + env.get("WAITGUARD_TOKEN", "")})
                with urllib.request.urlopen(req, timeout=1):
                    break
            except OSError:
                time.sleep(.2)
        else:
            raise RuntimeError("API did not become ready. Check API token configuration.")
        subprocess.run([sys.executable, "-m", "streamlit", "run", "dashboard/app.py",
                        "--server.address", "127.0.0.1"], cwd=root, env=env, check=True)
    finally:
        api.terminate()
        try:
            api.wait(timeout=5)
        except subprocess.TimeoutExpired:
            api.kill()
            api.wait()

if __name__ == "__main__":
    main()

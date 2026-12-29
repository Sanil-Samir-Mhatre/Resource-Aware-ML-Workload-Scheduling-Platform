"""Local smoke test for API and Streamlit rendering."""
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from streamlit.testing.v1 import AppTest

def main():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    os.environ["WAITGUARD_API_URL"] = url
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "api.main:app", "--host",
                             "127.0.0.1", "--port", str(port)], creationflags=flags)
    def request(path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(url + path, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=2) as response:
            return json.load(response)
    try:
        for _ in range(100):
            try:
                request("/policies")
                break
            except OSError:
                time.sleep(.2)
        else:
            raise RuntimeError("API did not start")
        request("/reset", {"count": 4, "round_seconds": 5})
        request("/start", {"speed": 1000})
        time.sleep(1)
        request("/pause", {})
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "dashboard" / "app.py"),
                                default_timeout=30).run()
        if app.exception:
            raise RuntimeError(str(app.exception))
        print("Dashboard rendered with live API data.")
    finally:
        proc.terminate()
        proc.wait(timeout=10)

if __name__ == "__main__":
    main()

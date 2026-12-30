import socket
import webbrowser

import uvicorn

from .api import app

if __name__ == "__main__":
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        print(f"TrafficHub is running at {url}. Press Control-C to stop.")
        webbrowser.open(url)
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1"))
        server.run(sockets=[sock])

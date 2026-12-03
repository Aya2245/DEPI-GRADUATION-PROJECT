"""Start the local Gradio chat interface on the first available local port."""
import os
import socket


def find_available_port(start: int = 7860, stop: int = 7880) -> int:
    """Find an IPv4 loopback port that Windows currently allows us to bind."""
    for port in range(start, stop + 1):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            try:
                probe.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError(f"No free Gradio port found in range {start}-{stop}")


if __name__ == "__main__":
    requested = os.getenv("GRADIO_SERVER_PORT")
    port = int(requested) if requested else find_available_port()
    print(f"Starting Gradio at http://127.0.0.1:{port}")
    from src.gradio_app import demo

    demo.launch(server_name="127.0.0.1", server_port=port)

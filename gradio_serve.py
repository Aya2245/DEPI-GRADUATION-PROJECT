"""Start the local Gradio chat interface."""
from src.gradio_app import demo

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)

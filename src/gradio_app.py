"""Local Arabic RTL chat UI using the same manager and tools as the API."""
from __future__ import annotations

import gradio as gr

from .conversation import ConversationManager
from .feature_engineering import load_stack


# The Gradio server is a separate process from FastAPI in local runs.
load_stack()
manager = ConversationManager()


def respond(message: str, history: list[dict] | None, state: dict | None):
    history = list(history or [])
    turn = manager.turn(message, state or {})
    history.extend([
        {"role": "user", "content": message},
        {"role": "assistant", "content": turn.reply_ar},
    ])
    status = (
        f"استخدام LLM لاستخراج الخانات: {'نعم' if turn.llm_used else 'لا'}؛ "
        f"استخدامه لصياغة الرد: {'نعم' if turn.llm_reply_used else 'لا (رد احتياطي/سؤال ثابت)'}"
    )
    return "", history, turn.session_state, status


with gr.Blocks(title="مساعد الموبايلات") as demo:
    gr.Markdown("# مساعد الموبايلات\nلترشيح موديلات للشراء أو تقدير سعر موديل للبيع.")
    # Gradio 6 uses message dictionaries as the default Chatbot format and
    # removed the older ``type="messages"`` constructor argument.
    chat = gr.Chatbot(height=500, rtl=True)
    state = gr.State({})
    llm_status = gr.Markdown("حالة LLM هتظهر هنا بعد أول رسالة.")
    with gr.Row():
        message = gr.Textbox(
            placeholder="مثال: عايزة أشتري موبايل بميزانية ٢٠ ألف...",
            rtl=True,
            scale=8,
            show_label=False,
        )
        send = gr.Button("إرسال", variant="primary", scale=1)
    clear = gr.Button("محادثة جديدة")
    message.submit(respond, [message, chat, state], [message, chat, state, llm_status])
    send.click(respond, [message, chat, state], [message, chat, state, llm_status])
    clear.click(lambda: ([], {}, "", "تم بدء محادثة جديدة."), outputs=[chat, state, message, llm_status])


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)

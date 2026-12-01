"""Interactive terminal runner for the stateful Arabic phone assistant."""
from __future__ import annotations

from .conversation import ConversationManager


def main() -> None:
    manager = ConversationManager()
    state: dict = {}
    print("مساعد الهواتف جاهز. اكتب /exit للخروج. كل محادثة جديدة تبدأ بحالة جديدة.")
    while True:
        try:
            message = input("أنتِ: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nتم إنهاء المحادثة.")
            break
        if message.casefold() in {"/exit", "/quit", "خروج"}:
            print("مع السلامة.")
            break
        if not message:
            continue
        turn = manager.turn(message, state)
        state = turn.session_state
        print(f"المساعد: {turn.reply_ar}")
        print(f"[LLM استخراج الخانات: {'نعم' if turn.llm_used else 'لا'}؛ صياغة الرد: {'نعم' if turn.llm_reply_used else 'لا'}]")
        if turn.status == "error":
            print("(تعذر إكمال الدور؛ احتفظ بالرسالة وجرب مرة أخرى.)")


if __name__ == "__main__":
    main()

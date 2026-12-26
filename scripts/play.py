"""Игра в консоли: python -m scripts.play [--new] [--rerank]"""
import sys

from app.bootstrap import agent_factory  # первым: загружает .env

from langfuse import get_client, propagate_attributes
from openai import APIError

from app.metrics import usage_line


def ask_confirmation(agent) -> None:
    while agent.question:  # граф ждёт решения человека
        print(agent.question)
        choice = input("(да/нет) > ").strip().lower()
        if choice in ("да", "нет"):
            answer = agent.confirm(choice == "да")
            if not agent.question:
                print(f"{answer}\n  [{usage_line(agent.usage)}]")


def main() -> None:
    langfuse = get_client()
    agent = agent_factory("--rerank" in sys.argv)("default")
    if "--new" in sys.argv:
        agent.reset()
    print(f"Партия: {agent.store.load('default').as_dict()}\nЧто делаете? (выход: exit)")
    try:
        ask_confirmation(agent)  # незаданный до конца вопрос из прошлого запуска
        while (text := input("\n> ").strip()) != "exit":
            if not text:
                continue
            try:
                with propagate_attributes(session_id="console-default"):
                    answer = agent.reply(text)
                    if not agent.question:
                        print(f"{answer}\n  [{usage_line(agent.usage)}]")
                    ask_confirmation(agent)
            except APIError as e:
                print(f"Модель недоступна: {e}. Проверьте LM Studio и повторите.")
    finally:
        langfuse.flush()


if __name__ == "__main__":
    main()

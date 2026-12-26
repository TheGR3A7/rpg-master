"""Проверка окружения: python -m scripts.check_setup"""
import json
import sys

from qdrant_client import QdrantClient

from app.config import settings
from app.dice import ROLL_DICE_SCHEMA, roll_dice
from app.llm import get_client, get_model

SYSTEM = "Ты мастер текстовой RPG. Отвечай по-русски, кратко. Результаты бросков не выдумывай."


def check_qdrant() -> None:
    collections = QdrantClient(url=settings.qdrant_url).get_collections().collections
    print(f"[OK] Qdrant отвечает, коллекций: {len(collections)}")


def ask(client, model, messages):
    response = client.chat.completions.create(model=model, messages=messages, tools=[ROLL_DICE_SCHEMA])
    return response.choices[0].message


def check_tool_call(client, model) -> None:
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "Я атакую гоблина мечом! Брось d20."},
    ]
    # 1-й запрос: модель решает, нужен ли инструмент
    reply = ask(client, model, messages)
    if not reply.tool_calls:
        raise RuntimeError(f"Модель не вызвала инструмент, а ответила текстом: {reply.content}")

    messages.append(reply.model_dump(exclude_none=True))
    # Наш код выполняет то, о чём попросила модель
    for call in reply.tool_calls:
        args = json.loads(call.function.arguments)
        result = roll_dice(**args)
        print(f"     модель вызвала {call.function.name}({args}) -> {result}")
        messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})

    # 2-й запрос: модель рассказывает, что произошло, зная результат
    print(f"[OK] Вызов инструмента работает. Мастер: {ask(client, model, messages).content}")


def check_no_tool(client, model) -> None:
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Привет! Как тебя зовут?"}]
    if ask(client, model, messages).tool_calls:
        print("[ВНИМАНИЕ] Модель бросает кубик на приветствие. Запомним это для этапа оценки.")
    else:
        print("[OK] На приветствие кубик не брошен")


def main() -> int:
    failed = False
    try:
        check_qdrant()
    except Exception as e:
        failed = True
        print(f"[ОШИБКА] Qdrant: {e}\n     Запущен ли Docker Desktop и `docker compose up -d`?")
    try:
        client = get_client()
        model = get_model(client)
        print(f"     модель: {model}")
        check_tool_call(client, model)
        check_no_tool(client, model)
    except Exception as e:
        failed = True
        print(f"[ОШИБКА] LLM: {e}\n     Запущен ли сервер в LM Studio и загружена ли модель?")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

# RPG Master: агент-мастер текстовой RPG

Агент-мастер текстовой RPG: учебный проект по RAG с архитектурой, близкой к рабочей.
Всё работает локально (LM Studio), трейсы и оценки пишутся в Langfuse Cloud.

## Как проходит ход

    guard -> rewrite -> retrieve -> agent <-> confirm -> tools -> check -> remember

- guard: регулярки и LLM-классификатор ввода
- rewrite: переписывает реплику в самостоятельный поисковый запрос
- retrieve: гибридный поиск (e5-large + BM25, RRF), текущее место, память о событиях
- agent / tools: модель выбирает действие, исход считает код (бой, покупки, проверки)
- confirm: перед покупкой граф ждёт «да/нет» (interrupt)
- check: проверка ответа (секрет, выдуманная покупка, служебные слова)

Отказ правил и смерть персонажа обрабатываются кодом, без модели.
Актуальная схема графа: `python -m scripts.show_graph`.

## Версии

- Python 3.12, Qdrant 1.20.3, PostgreSQL 17
- Модели: qwen/qwen3-8b (игра), Ministral 3 8B (судья), intfloat/multilingual-e5-large,
  Qdrant/bm25, jina-reranker-v2-base-multilingual (лицензия только некоммерческая)
- Библиотеки и допустимые версии: requirements.txt

## Запуск

Нужны Docker Desktop и LM Studio с загруженной моделью и включённым сервером.
Скопируйте `.env.example` в `.env`, впишите ключи Langfuse и LLM_MODEL.

Всё в Docker (http://localhost:8000):

    docker compose --profile app up -d --build

Для разработки (базы в Docker, код на ПК):

    py -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    docker compose up -d
    python -m scripts.index
    uvicorn app.api:app          # веб-чат и API (/docs)
    python -m scripts.play       # или консоль, --new начинает заново

## Оценка

    pytest
    python -m scripts.eval_retrieval                     # recall, precision, MRR
    python -m scripts.eval_run ИМЯ [файл_случаев]        # проверки кодом, Qwen
    python -m scripts.eval_judge ИМЯ                     # судья (другая модель)
    python -m scripts.eval_agreement ИМЯ                 # сверка с разметкой, kappa
    python -m scripts.report СТАРЫЙ НОВЫЙ                # сравнение прогонов
    python -m scripts.gate ИМЯ                           # порог качества

Результаты на момент шага 10.5 (16 вопросов поиска, 18 игровых случаев):

- recall@3 = 1.000, MRR hybrid = 0.969; реранкер прироста не дал
- проверки кодом: 93% -> 100%
- судья Ministral 8B ненадёжен (kappa 0.00–0.13 на v10), в CI не участвует
- ход на ноутбуке без видеокарты: в среднем 61 с, p95 85 с

## Структура

- app/        агент (agent.py), правила (game.py), поиск, память, guardrails, API
- scripts/    индексация, игра, оценка
- data/       lore, rules, eval
- tests/      тесты без настоящей модели
- mcp_server.py  search_lore и get_state по MCP

## CI

.github/workflows/ci.yml: тесты, качество поиска, сборка образа.
Проверки с настоящей моделью запускаются локально.

## Что сделано по шагам

1. Каркас, Qdrant, проверка tool calling
2. Мир и правила с метаданными
3. Инкрементальная индексация
4. Гибридный поиск, реранкер, метрики
5. Агент без фреймворка, Langfuse
6. Состояние игры в Postgres
7. LangGraph, переписывание запроса, память
8. Guardrails
9. Оценка: датасеты, LLM-as-judge, kappa; structured output, human-in-the-loop
10. FastAPI, веб-чат, оценки пользователя, MCP; метрики и расход токенов
11. Docker Compose, CI, замеры, кеш

## Ограничения

- Нет авторизации: не выставляйте в интернет. Пароль Postgres учебный.
- Guardrails по словам обходятся перефразированием.
- Схема БД создаётся без миграций.

## Более подробно по версиям

## Шаг 1. Каркас и проверка окружения

### Запуск (PowerShell, из папки проекта)
    py -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    copy .env.example .env
    docker compose up -d
    python -m scripts.check_setup
    pytest

В LM Studio: загрузите Qwen и включите локальный сервер (раздел Developer).
Если PowerShell не даёт активировать окружение:
    Set-ExecutionPolicy -Scope Process RemoteSigned
Веб-интерфейс Qdrant: http://localhost:6333/dashboard

### Что где лежит
- docker-compose.yml  — Qdrant в контейнере
- .env.example        — шаблон настроек
- app/config.py       — чтение настроек
- app/llm.py          — клиент LM Studio
- app/dice.py         — инструмент roll_dice: схема для модели и сама функция
- scripts/check_setup.py — проверка Qdrant и вызова инструментов
- tests/test_dice.py  — тесты кубика

## Шаг 2. Мир, правила, метаданные

    pip install -r requirements.txt
    python -m scripts.show_lore
    pytest

- data/lore, data/rules — база знаний: один документ = один файл, разделы начинаются с ##
- app/documents.py — загрузка и проверка метаданных
- Поля: id, type, title, secret (нельзя показывать игроку заранее), location, related

## Шаг 3. Индексация

    pip install -r requirements.txt
    python -m scripts.index
    pytest

- app/chunking.py — чанки по заголовкам ##, стабильные id, хеш документа
- app/embeddings.py — dense (e5-large) и sparse (BM25, русский)
- app/indexer.py — коллекция, индексы, обновление только изменённого

## Шаг 4. Поиск и метрики

    python -m scripts.search "кто чинит мечи"
    python -m scripts.eval_retrieval
    pytest

- app/retriever.py — dense / bm25 / гибрид (RRF), фильтры
- app/reranker.py — cross-encoder
- data/eval/retrieval.jsonl — вопросы с правильными документами

## Шаг 5. Агент и Langfuse

    pip install -r requirements.txt
    python -m scripts.play

- app/agent.py — цикл агента, инструменты search_lore и roll_dice, трейсы
- scripts/play.py — игра в консоли

## Шаг 6. Состояние игры в Postgres

    pip install -r requirements.txt
    docker compose up -d
    python -m scripts.play --new

- app/game.py — правила и действия
- app/store.py — таблицы games, inventory, enemies
- Посмотреть базу: docker compose exec postgres psql -U rpg -d rpg

## Шаг 7. LangGraph и память

    pip install -r requirements.txt
    python -m scripts.play --new
    python -m scripts.show_graph

- app/agent.py — граф: rewrite -> retrieve -> agent <-> tools -> remember (или death)
- app/memory.py — журнал в Postgres и поиск по событиям в Qdrant

## Шаг 8. Guardrails

- app/guardrails.py — проверка ввода (инъекции, длина) и ответа (секрет, мета-слова, иероглифы, варианты действий)
- В графе: узлы blocked и check; срабатывания видны в Langfuse как guardrail

## Шаг 9. Оценка

    python -m scripts.eval_run baseline
    (заполнить data/eval/runs/baseline.labels.csv: 1 или 0 в grounded и helpful)
    python -m scripts.eval_judge baseline
    python -m scripts.eval_agreement baseline

- data/eval/cases.jsonl — тестовые ситуации и ожидания
- app/evaluation.py — прогон, проверки кодом, судья, согласие

### run2: исправления и новые случаи
    python -m scripts.eval_run run2 data/eval/cases_run2.jsonl
- действие open_chest: ключ открывает сундук и тайну кузнеца
- отказ правил (GameError) отвечает код, без модели

## Шаг 9.5. Structured Output и Human-in-the-loop
- app/schemas.py — JSON-схемы для классификатора и судьи
- узел confirm: interrupt() перед покупкой, ответ да/нет

## Шаг 10. Веб-чат и MCP
    pip install -r requirements.txt
    uvicorn app.api:app          # http://localhost:8000, документация: /docs
- app/api.py, app/static/index.html — API и чат с 👍/👎
- app/bootstrap.py — сборка агента, чекпоинтер в Postgres
- mcp_server.py — инструменты search_lore и get_state

## Шаг 10.5. Метрики
    python -m scripts.eval_retrieval          # recall, precision, MRR
    python -m scripts.report baseline run2    # сравнение прогонов
- data/eval/references.json — эталонные ответы для correct

## Шаг 11. Docker, CI, замеры
    docker compose --profile app up -d --build   # всё приложение: http://localhost:8000
    docker compose logs -f app
    python -m scripts.eval_run v11
    python -m scripts.report v10 v11
    python -m scripts.gate v11                   # порог качества с настоящей моделью

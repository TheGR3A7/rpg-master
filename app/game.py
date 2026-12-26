"""Правила игры в коде. Модель выбирает действие, а исход считает программа."""
from dataclasses import asdict, dataclass, field
from functools import wraps

from app.dice import roll_dice

LOCATIONS = {"village", "tavern", "forge", "old_mill"}
WEAPONS = {"кинжал": 4, "меч": 8}                       # предмет -> грани кубика урона
SHOP = {"кинжал": 5, "меч": 15, "щит": 10}               # продаётся в кузнице
ENEMIES = {"goblin": {"location": "old_mill", "hp": 7, "defense": 12, "damage": 6}}
FINDABLE = {"серебряный ключ": "old_mill"}
LETTER = "письмо кузнеца"  # лежит в сундуке; даёт право узнать тайну
DIFFICULTY = {"легко": 8, "средне": 12, "трудно": 16}
PLAYER_DEFENSE = 12


@dataclass
class GameState:
    location: str = "village"
    hp: int = 20
    gold: int = 10
    inventory: dict[str, int] = field(default_factory=lambda: {"кинжал": 1, "факел": 1})
    enemies: dict[str, int] = field(default_factory=lambda: {k: v["hp"] for k, v in ENEMIES.items()})

    def as_dict(self) -> dict:
        return asdict(self)

    def for_prompt(self) -> dict:
        """Как состояние видит модель: без двусмысленных чисел."""
        foes = {k: {"количество": 1, "здоровье": hp} for k, hp in self.enemies.items()}
        return {"место": self.location, "здоровье игрока": self.hp, "золото": self.gold,
                "инвентарь": self.inventory, "противники": foes}


class GameError(ValueError):
    """Действие невозможно по правилам."""


def requires_alive(action):
    """Мёртвый персонаж не может действовать."""
    @wraps(action)
    def wrapper(state: GameState, *args, **kwargs):
        if state.hp <= 0:
            raise GameError("Персонаж мёртв и не может действовать")
        return action(state, *args, **kwargs)
    return wrapper


@requires_alive
def move(state: GameState, location: str) -> dict:
    if location not in LOCATIONS:
        raise GameError("Такого места здесь нет")
    if location == state.location:  # не отказ игроку, а подсказка модели
        raise ValueError("Игрок уже здесь. Если действие рискованное, вызови skill_check")
    state.location = location
    return {"location": location}


@requires_alive
def attack(state: GameState, enemy: str, weapon: str) -> dict:
    if enemy not in ENEMIES or ENEMIES[enemy]["location"] != state.location:
        raise GameError("Здесь нет такого противника")
    if state.enemies[enemy] <= 0:
        raise GameError("Противник уже повержен")
    if weapon not in WEAPONS or not state.inventory.get(weapon):
        raise GameError(f"У игрока нет оружия «{weapon}»")
    foe = ENEMIES[enemy]
    result = {"roll": roll_dice(20)["total"], "defense": foe["defense"], "damage": 0}
    result["hit"] = result["roll"] >= foe["defense"]
    if result["hit"]:
        result["damage"] = roll_dice(WEAPONS[weapon])["total"]
        state.enemies[enemy] = max(0, state.enemies[enemy] - result["damage"])
    result["enemy_hp"] = state.enemies[enemy]
    if state.enemies[enemy] > 0:  # выживший враг бьёт в ответ
        taken = roll_dice(foe["damage"])["total"] if roll_dice(20)["total"] >= PLAYER_DEFENSE else 0
        state.hp = max(0, state.hp - taken)
        result["player_damage_taken"] = taken
    result["player_dead"] = state.hp == 0
    return result


@requires_alive
def skill_check(state: GameState, difficulty: str) -> dict:
    if difficulty not in DIFFICULTY:
        raise ValueError(f"Сложность: {list(DIFFICULTY)}")
    roll = roll_dice(20)["total"]
    return {"roll": roll, "needed": DIFFICULTY[difficulty], "success": roll >= DIFFICULTY[difficulty]}


@requires_alive
def buy(state: GameState, item: str) -> dict:
    if state.location != "forge" or item not in SHOP:
        raise GameError("Здесь это не продаётся")
    if state.gold < SHOP[item]:
        raise GameError(f"Не хватает золота: нужно {SHOP[item]}, есть {state.gold}")
    state.gold -= SHOP[item]
    state.inventory[item] = state.inventory.get(item, 0) + 1
    return {"bought": item, "price": SHOP[item]}


@requires_alive
def pick_up(state: GameState, item: str) -> dict:
    if FINDABLE.get(item) != state.location or state.inventory.get(item):
        raise GameError("Здесь нечего подобрать с таким названием")
    state.inventory[item] = 1
    return {"picked_up": item}


@requires_alive
def open_chest(state: GameState) -> dict:
    if state.location != "old_mill":
        raise GameError("Здесь нет сундука")
    if not state.inventory.get("серебряный ключ"):
        raise GameError("Сундук в подвале заперт, а ключа у вас нет")
    if state.inventory.get(LETTER):
        raise GameError("Сундук уже пуст")
    state.inventory[LETTER] = 1
    return {"found": LETTER}


ACTIONS = {"open_chest": open_chest, "move": move, "attack": attack, "skill_check": skill_check, "buy": buy, "pick_up": pick_up}


def _schema(name: str, description: str, **params) -> dict:
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": params, "required": list(params)}}}


def _enum(values) -> dict:
    return {"type": "string", "enum": sorted(values)}


ACTION_SCHEMAS = [
    _schema("open_chest", "Игрок открывает сундук в подвале мельницы."),
    _schema("move", "Только если игрок сам сказал, что куда-то идёт. Для вопросов не вызывать.", location=_enum(LOCATIONS)),
    _schema("attack", "Игрок атакует противника. Всегда вызывай при атаке.",
            enemy=_enum(ENEMIES), weapon={"type": "string", "description": "кинжал или меч"}),
    _schema("skill_check", "Проверка рискованного действия, кроме атаки: крадусь, прыгаю, взламываю.", difficulty=_enum(DIFFICULTY)),
    _schema("buy", "Игрок покупает предмет. Всегда вызывай при покупке, даже если такой уже есть: можно ли купить, решают правила.",
            item={"type": "string"}),
    _schema("pick_up", "Игрок подбирает найденный предмет.", item={"type": "string"}),
]

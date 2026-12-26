import pytest

from app import game


def test_cannot_attack_absent_enemy():
    with pytest.raises(game.GameError):
        game.attack(game.GameState(), "goblin", "кинжал")


def test_hit_reduces_enemy_hp(monkeypatch):
    monkeypatch.setattr(game, "roll_dice", lambda sides, count=1: {"total": sides})
    state = game.GameState(location="old_mill")
    assert game.attack(state, "goblin", "кинжал")["hit"]
    assert state.enemies["goblin"] == 3
    assert state.hp == 14


def test_no_money_no_sword():
    state = game.GameState(location="forge")
    with pytest.raises(game.GameError):
        game.buy(state, "меч")
    assert state.gold == 10 and "меч" not in state.inventory


def test_dead_player_cannot_act():
    with pytest.raises(game.GameError):
        game.move(game.GameState(hp=0), "forge")


def test_counterattack_can_kill(monkeypatch):
    monkeypatch.setattr(game, "roll_dice", lambda sides, count=1: {"total": sides})
    state = game.GameState(location="old_mill", hp=1)
    assert game.attack(state, "goblin", "кинжал")["player_dead"]
    assert state.hp == 0


def test_chest_needs_key():
    state = game.GameState(location="old_mill")
    with pytest.raises(game.GameError):
        game.open_chest(state)
    state.inventory["серебряный ключ"] = 1
    assert game.open_chest(state)["found"] == game.LETTER
    assert state.inventory[game.LETTER] == 1

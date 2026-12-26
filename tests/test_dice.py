import pytest

from app.dice import roll_dice


def test_rolls_in_range():
    result = roll_dice(6, 10)
    assert len(result["rolls"]) == 10
    assert all(1 <= r <= 6 for r in result["rolls"])
    assert result["total"] == sum(result["rolls"])


@pytest.mark.parametrize("sides,count", [(7, 1), (20, 0), (20, 11)])
def test_bad_arguments(sides, count):
    with pytest.raises(ValueError):
        roll_dice(sides, count)

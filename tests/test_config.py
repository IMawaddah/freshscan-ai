from freshscan.config import ARABIC_NAMES, CLASS_NAMES, EMOJIS, ITEMS, parse_label


def test_twenty_classes_fresh_then_rotten():
    assert len(CLASS_NAMES) == 20
    assert CLASS_NAMES[0] == "FreshApple" and CLASS_NAMES[10] == "RottenApple"


def test_every_item_has_arabic_name_and_emoji():
    assert set(ITEMS) == set(ARABIC_NAMES) == set(EMOJIS)


def test_parse_label():
    assert parse_label("FreshStrawberry") == ("Strawberry", True)
    assert parse_label("RottenBellpepper") == ("Bellpepper", False)

"""Paths, class names and display labels shared by the app and the models."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
CLASSIFIER_PATH = MODELS_DIR / "best_fruit_model.keras"
SCORE_MODEL_PATH = MODELS_DIR / "best_model-2.pth"

IMG_SIZE = (224, 224)

ITEMS = ["Apple", "Banana", "Bellpepper", "Carrot", "Cucumber",
         "Mango", "Orange", "Potato", "Strawberry", "Tomato"]

# Same order as the classifier's output layer.
CLASS_NAMES = [f"Fresh{i}" for i in ITEMS] + [f"Rotten{i}" for i in ITEMS]

ARABIC_NAMES = {
    "Apple": "تفاح", "Banana": "موز", "Bellpepper": "فلفل", "Carrot": "جزر",
    "Cucumber": "خيار", "Mango": "مانجو", "Orange": "برتقال", "Potato": "بطاطس",
    "Strawberry": "فراولة", "Tomato": "طماطم",
}

EMOJIS = {
    "Apple": "🍎", "Banana": "🍌", "Bellpepper": "🫑", "Carrot": "🥕", "Cucumber": "🥒",
    "Mango": "🥭", "Orange": "🍊", "Potato": "🥔", "Strawberry": "🍓", "Tomato": "🍅",
}


def parse_label(label: str) -> tuple[str, bool]:
    """'RottenMango' -> ('Mango', False)."""
    is_fresh = label.startswith("Fresh")
    return label.removeprefix("Fresh").removeprefix("Rotten"), is_fresh

import os
import json
import re
from fractions import Fraction
from typing import Literal, Optional

import requests
from bs4 import BeautifulSoup
from flask import Flask, request, jsonify, render_template
from pydantic import BaseModel, field_validator, model_validator

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "gemma3:4b"
SUPABASE_URL = os.environ.get("SUPABASE_EDGE_FUNCTION_URL", "")
API_KEY = os.environ.get("RECIPE_INGEST_API_KEY", "")

DEFAULT_KCAL_TARGET = 575
DEFAULT_KCAL_TOLERANCE = 0.10
DEFAULT_PROTEIN_TARGET = 43.0
DEFAULT_PROTEIN_TOLERANCE = 0.15

BS_MIN_TEXT_LENGTH = 200
OLLAMA_MAX_RETRIES = 3

# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

CATEGORY_TYPE = Literal[
    "breakfast", "lunch", "dinner", "snack",
    "dessert", "appetizer", "side-dish"
]


class Ingredient(BaseModel):
    name: str
    amount: str = "0"
    unit: str = ""
    kcal_per_unit: float = 0.0
    protein_per_unit: float = 0.0
    carbs_per_unit: float = 0.0
    fat_per_unit: float = 0.0

    @field_validator("amount", "unit", mode="before")
    @classmethod
    def coerce_none_to_str(cls, v):
        if v is None:
            return ""
        return str(v)

    @field_validator("kcal_per_unit", "protein_per_unit", "carbs_per_unit", "fat_per_unit", mode="before")
    @classmethod
    def coerce_none_macro(cls, v):
        if v is None:
            return 0.0
        return v


class Macros(BaseModel):
    calories: int
    protein: float
    carbs: float
    fat: float


class OllamaRecipe(BaseModel):
    title: str
    description: str
    category: CATEGORY_TYPE
    ingredients: list[Ingredient]
    instructions: list[str]
    macros: Macros
    servings: int
    prep_time: Optional[int] = None
    cook_time: Optional[int] = None
    quantity_check_notes: str = ""

    @model_validator(mode="before")
    @classmethod
    def coerce_ollama_quirks(cls, data):
        """Normalise common Ollama output deviations before field validation.

        Handles two observed failure modes:
        1. macros dict missing — Ollama returns flat keys like total_calories,
           total_protein, total_carbs, total_fat at the recipe top level.
        2. String fields returned as null — description and quantity_check_notes
           both appear as None even though the schema says string.
        """
        if not isinstance(data, dict):
            return data

        # Coerce None → "" for optional string fields Ollama may nullify
        for field in ("description", "quantity_check_notes"):
            if data.get(field) is None:
                data[field] = ""

        # Reconstruct macros from flat top-level keys when the dict is absent
        if "macros" not in data or data["macros"] is None:
            def _pick(keys):
                return next((data.get(k) for k in keys if data.get(k) is not None), 0)
            data["macros"] = {
                "calories": _pick(("total_calories", "calories")),
                "protein":  _pick(("total_protein",  "protein")),
                "carbs":    _pick(("total_carbs",    "carbs")),
                "fat":      _pick(("total_fat",      "fat")),
            }

        return data

    @field_validator("servings", mode="before")
    @classmethod
    def coerce_servings(cls, v):
        if isinstance(v, int):
            return v
        # "10 tot 12 personen", "10-12", "serves 4" → take first integer found
        m = re.search(r"\d+", str(v))
        return int(m.group()) if m else 1

    @field_validator("prep_time", "cook_time", mode="before")
    @classmethod
    def coerce_time(cls, v):
        if v is None:
            return None
        if isinstance(v, int):
            return v
        # Extract the first integer found in strings like "30minuten min" or "1uur 30minuten"
        # Convert "1 hour 30 min" style: sum up hours×60 + minutes
        hours = re.search(r"(\d+)\s*(?:hour|hr|uur)", str(v), re.I)
        mins  = re.search(r"(\d+)\s*(?:min)", str(v), re.I)
        if hours or mins:
            return (int(hours.group(1)) * 60 if hours else 0) + (int(mins.group(1)) if mins else 0)
        # Fallback: grab first number
        m = re.search(r"\d+", str(v))
        return int(m.group()) if m else None


# ---------------------------------------------------------------------------
# Unit conversion
# ---------------------------------------------------------------------------

IMPERIAL_TO_METRIC: dict[str, tuple[str, float]] = {
    # Normalise variant spellings → standard metric (factor 1.0 = no scale)
    "gr":    ("g",  1.0),
    # Large metric → base metric
    "kg":    ("g",  1000.0),
    "kilo":  ("g",  1000.0),
    "kilogram": ("g", 1000.0),
    "l":     ("ml", 1000.0),
    "liter": ("ml", 1000.0),
    "litre": ("ml", 1000.0),
    "liter(s)": ("ml", 1000.0),
    # Imperial weight/volume
    "oz":    ("g",  28.3495),
    "lb":    ("g",  453.592),
    "lbs":   ("g",  453.592),
    "cup":   ("g",  240.0),
    "cups":  ("g",  240.0),
    "fl oz": ("ml", 29.574),
    "floz":  ("ml", 29.574),
    "pint":  ("ml", 473.176),
    "pints": ("ml", 473.176),
    "quart": ("ml", 946.353),
    "quarts": ("ml", 946.353),
    # tsp/tbsp → ml so oil/liquid measurements can match the USDA lookup table.
    # Spices (tsp) won't match any lookup entry and fall back to Ollama estimates.
    "tbsp":  ("ml", 14.787),
    "tsp":   ("ml", 4.929),
}


def parse_amount(amount_str: str) -> float:
    amount_str = amount_str.strip()
    # Range: take the first value (handles – en-dash and - hyphen)
    range_match = re.match(r"^([\d\s.,/]+)[–\-]([\d\s.,/]+)$", amount_str)
    if range_match:
        amount_str = range_match.group(1).strip()
    # Mixed number: "1 1/2"
    mixed = re.match(r"^(\d+)\s+(\d+/\d+)$", amount_str)
    if mixed:
        return int(mixed.group(1)) + float(Fraction(mixed.group(2)))
    # Fraction: "1/2"
    if "/" in amount_str:
        return float(Fraction(amount_str))
    # Dutch/European comma-decimal: "1,5" → 1.5 (only when comma is decimal separator,
    # i.e. exactly one comma and no dot)
    if "," in amount_str and "." not in amount_str:
        amount_str = amount_str.replace(",", ".")
    return float(amount_str)


def convert_ingredients_to_metric(ingredients: list[Ingredient]) -> list[Ingredient]:
    result = []
    for ing in ingredients:
        unit_lower = ing.unit.lower().strip()
        if unit_lower in IMPERIAL_TO_METRIC:
            metric_unit, factor = IMPERIAL_TO_METRIC[unit_lower]
            try:
                old_amount = parse_amount(ing.amount)
            except (ValueError, ZeroDivisionError):
                result.append(ing)
                continue
            new_amount = old_amount * factor
            result.append(Ingredient(
                name=ing.name,
                amount=str(round(new_amount, 2)),
                unit=metric_unit,
                kcal_per_unit=ing.kcal_per_unit / factor,
                protein_per_unit=ing.protein_per_unit / factor,
                carbs_per_unit=ing.carbs_per_unit / factor,
                fat_per_unit=ing.fat_per_unit / factor,
            ))
        else:
            result.append(ing)
    return result


def normalize_ingredient_macros(ingredients: list[Ingredient], macros: Macros) -> list[Ingredient]:
    """
    Calibrate per-unit macro values so that Σ(amount × kcal_per_unit) matches
    Ollama's whole-recipe calorie total.

    Fixes the common LLM mistake of returning kcal/100g instead of kcal/1g.
    Example: Ollama returns kcal_per_unit=717 for butter in grams
             (should be 7.17). Scale factor = reported_total / ingredient_sum
             corrects all four macro fields uniformly.

    Only applies when the ingredient sum differs from the reported total by
    more than 20% — avoids over-correcting minor LLM rounding noise.
    """
    if macros.calories <= 0:
        return ingredients

    ing_kcal_sum = 0.0
    for ing in ingredients:
        if ing.kcal_per_unit <= 0:
            continue
        try:
            ing_kcal_sum += parse_amount(ing.amount) * ing.kcal_per_unit
        except (ValueError, ZeroDivisionError):
            pass

    if ing_kcal_sum <= 0:
        return ingredients

    scale = macros.calories / ing_kcal_sum
    if 0.8 <= scale <= 1.2:
        return ingredients  # close enough — no correction needed

    return [
        Ingredient(
            name=ing.name,
            amount=ing.amount,
            unit=ing.unit,
            kcal_per_unit=round(ing.kcal_per_unit * scale, 8),
            protein_per_unit=round(ing.protein_per_unit * scale, 8),
            carbs_per_unit=round(ing.carbs_per_unit * scale, 8),
            fat_per_unit=round(ing.fat_per_unit * scale, 8),
        )
        for ing in ingredients
    ]


def sanitize_per_unit_macros(ingredients: list[Ingredient]) -> list[Ingredient]:
    """
    Detect and fix physically-impossible per-unit macro values before lookup.

    Two Ollama failure modes for unit='g'/'ml' ingredients:
    1. Per-100g values: kcal_per_unit > 9.5 (pure fat ceiling is ~9 kcal/g)
       → divide all four macro fields by 100.
    2. Internally inconsistent: macro-derived kcal >> declared kcal
       e.g. protein_per_unit=3.88 implies 15.5 kcal/g but kcal_per_unit=1.4
       → zero all four fields so lookup/normalisation can take over.
    """
    result = []
    for ing in ingredients:
        if ing.unit not in ("g", "ml") or ing.kcal_per_unit <= 0:
            result.append(ing)
            continue

        kpu = ing.kcal_per_unit
        ppu = ing.protein_per_unit
        cpu = ing.carbs_per_unit
        fpu = ing.fat_per_unit

        if kpu > 9.5:
            # Per-100g mistake — divide by 100
            result.append(ing.model_copy(update={
                "kcal_per_unit":    round(kpu / 100, 8),
                "protein_per_unit": round(ppu / 100, 8),
                "carbs_per_unit":   round(cpu / 100, 8),
                "fat_per_unit":     round(fpu / 100, 8),
            }))
        elif ppu * 4 + cpu * 4 + fpu * 9 > kpu * 3:
            # Macro sum far exceeds declared kcal → internally inconsistent
            result.append(ing.model_copy(update={
                "kcal_per_unit": 0.0, "protein_per_unit": 0.0,
                "carbs_per_unit": 0.0, "fat_per_unit": 0.0,
            }))
        else:
            result.append(ing)
    return result


# ---------------------------------------------------------------------------
# Nutrition lookup table
# ---------------------------------------------------------------------------

_NUTRITION_STOP_WORDS = frozenset([
    "fresh", "raw", "cooked", "large", "small", "medium", "whole", "half",
    "diced", "chopped", "minced", "sliced", "boneless", "skinless", "dried",
    "canned", "frozen", "organic", "lean", "extra", "plain", "unsalted",
    "salted", "light", "reduced", "low", "high", "all", "purpose", "general",
    "regular", "standard", "fat", "free", "full", "finely", "roughly",
    "thinly", "thickly", "softened", "melted", "grated", "shredded", "peeled",
    "and", "with", "for", "the", "of",
])

# Module-level cache: list of (alias_token_frozenset, entry_dict), None until loaded
_NUTRITION_ALIASES = None  # type: Optional[list]


def _tokenize(text: str) -> frozenset:
    """Normalise an ingredient name into a set of meaningful tokens."""
    text = text.lower().replace("-", " ").replace("_", " ")
    tokens = re.sub(r"[^a-z\s]", "", text).split()
    return frozenset(t for t in tokens if t not in _NUTRITION_STOP_WORDS and len(t) >= 3)


def _build_nutrition_index() -> list[tuple[frozenset, dict]]:
    """Load and pre-tokenize nutrition_data.json (cached after first call)."""
    global _NUTRITION_ALIASES
    if _NUTRITION_ALIASES is not None:
        return _NUTRITION_ALIASES

    path = os.path.join(os.path.dirname(__file__), "nutrition_data.json")
    if not os.path.exists(path):
        _NUTRITION_ALIASES = []
        return _NUTRITION_ALIASES

    with open(path) as f:
        data = json.load(f)

    index = []
    for entry in data.get("entries", []):
        for alias in entry.get("aliases", []):
            tokens = _tokenize(alias)
            if tokens:
                index.append((tokens, entry))

    _NUTRITION_ALIASES = index
    return index


def lookup_ingredient_macros(name: str, unit: str):
    """
    Find per-unit nutritional values from the embedded USDA table.

    Only fires when ingredient unit is "g" or "ml" (post metric-conversion).
    Uses F1 token-overlap scoring against pre-tokenized aliases.
    Returns a per-unit macro dict or None if no confident match (F1 < 0.5).
    """
    if unit not in ("g", "ml", ""):
        return None

    candidates = _build_nutrition_index()
    if not candidates:
        return None

    query = _tokenize(name)
    if not query:
        return None

    best_score = 0.0
    best_entry = None

    for alias_tokens, entry in candidates:
        if entry["unit"] != unit:
            continue
        intersection = len(query & alias_tokens)
        if intersection == 0:
            continue
        precision = intersection / len(query)
        recall = intersection / len(alias_tokens)
        score = 2 * precision * recall / (precision + recall)
        if score > best_score:
            best_score = score
            best_entry = entry

    if best_score < 0.5 or best_entry is None:
        return None

    return {
        "kcal_per_unit":     best_entry["kcal"],
        "protein_per_unit":  best_entry["protein"],
        "carbs_per_unit":    best_entry["carbs"],
        "fat_per_unit":      best_entry["fat"],
    }


def apply_nutrition_lookup(ingredients, original_macros):
    """
    Override Ollama per-unit estimates with embedded table values for known foods.

    When at least one ingredient is matched, the whole-recipe macros are
    recalculated from the (now partly accurate) ingredient sum.  This prevents
    normalize_ingredient_macros from scaling accurate lookup values back toward
    Ollama's (potentially wrong) reported total.
    """
    result = []
    any_lookup = False

    for ing in ingredients:
        lu = lookup_ingredient_macros(ing.name, ing.unit)
        if lu is not None:
            result.append(ing.model_copy(update=lu))
            any_lookup = True
        else:
            result.append(ing)

    if not any_lookup:
        return result, original_macros

    # Recalculate whole-recipe macros from the corrected ingredient sum
    total_kcal = total_prot = total_carb = total_fat = 0.0
    for ing in result:
        if ing.kcal_per_unit <= 0:
            continue
        try:
            amt = parse_amount(ing.amount)
        except (ValueError, ZeroDivisionError):
            continue
        if amt <= 0:
            continue
        total_kcal += amt * ing.kcal_per_unit
        total_prot += amt * ing.protein_per_unit
        total_carb += amt * ing.carbs_per_unit
        total_fat  += amt * ing.fat_per_unit

    if total_kcal <= 0:
        return result, original_macros

    updated_macros = Macros(
        calories=round(total_kcal),
        protein=round(total_prot, 1),
        carbs=round(total_carb, 1),
        fat=round(total_fat, 1),
    )
    return result, updated_macros


# ---------------------------------------------------------------------------
# Serving math
# ---------------------------------------------------------------------------

def compute_serving(
    macros: Macros,
    servings: int,
    kcal_target: float = DEFAULT_KCAL_TARGET,
    kcal_tolerance: float = DEFAULT_KCAL_TOLERANCE,
    protein_target: float = DEFAULT_PROTEIN_TARGET,
    protein_tolerance: float = DEFAULT_PROTEIN_TOLERANCE,
) -> dict:
    servings = max(servings, 1)
    kcal_per = macros.calories / servings
    protein_per = macros.protein / servings
    return {
        "recommended_servings": 1,
        "kcal_per_serving": round(kcal_per, 1),
        "protein_per_serving_g": round(protein_per, 2),
        "carbs_per_serving_g": round(macros.carbs / servings, 2),
        "fat_per_serving_g": round(macros.fat / servings, 2),
        "within_kcal_target": abs(kcal_per - kcal_target) <= kcal_target * kcal_tolerance,
        "within_protein_target": abs(protein_per - protein_target) <= protein_target * protein_tolerance,
    }


# ---------------------------------------------------------------------------
# URL scraping
# ---------------------------------------------------------------------------

def fetch_url_text(url: str) -> str:
    resp = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()
    text = soup.get_text(separator="\n", strip=True)
    if len(text) < BS_MIN_TEXT_LENGTH:
        raise ValueError(
            "This page may use JavaScript rendering and could not be read. "
            "Try copying and pasting the recipe text directly."
        )
    return text


# ---------------------------------------------------------------------------
# Ollama parsing
# ---------------------------------------------------------------------------

def build_ollama_prompt(recipe_text: str) -> str:
    schema = OllamaRecipe.model_json_schema()
    return f"""Extract the recipe from the text below and return ONLY valid JSON matching this schema exactly.

Rules:
- LANGUAGE: Output ALL fields (title, description, instructions, ingredient names) in ENGLISH regardless of the source language. Translate naturally (e.g. "Spaghetti Bolognese met rundergehakt" → title "Spaghetti Bolognese with Ground Beef").
- INGREDIENT NAMES: Normalise every ingredient name to its standard English USDA equivalent (e.g. "biologisch runder gehakt" → "ground beef", "kipfilet" → "chicken breast", "roomboter" → "butter", "mager kwark" → "low fat quark", "courgette" → "zucchini", "aubergine" → "eggplant"). Use the simplest, most common English name.
- macros must be WHOLE RECIPE totals (if source shows per-serving values, multiply by servings count)
- all ingredient amounts should be in their original units from the recipe (metric conversion happens separately)
- kcal_per_unit means kcal PER ONE UNIT of the ingredient (e.g. per 1g → ~1.65 for chicken, per 1ml → ~0.61 for milk)
- kcal_per_unit, protein_per_unit, carbs_per_unit, fat_per_unit MUST be estimated from standard nutritional data and MUST never be 0; use values per 1 unit (e.g. chicken breast ~1.65 kcal/g, all-purpose flour ~3.64 kcal/g, olive oil ~8.84 kcal/g, egg ~1.43 kcal/g, milk ~0.61 kcal/ml)
- category must be exactly one of: breakfast, lunch, dinner, snack, dessert, appetizer, side-dish
- servings is how many people the recipe feeds (integer)
- instructions must be an array of strings (one string per step)
- amount must ALWAYS be a plain numeric string, never null or empty. For ranges like "400-500g" use the lower bound: amount "400", unit "g". For "14 oz – 1 lb" pick one: amount "400", unit "g". If quantity is truly unspecified (e.g. garnish), estimate a typical serving amount.
- unit must always be a string; use "" only if there is genuinely no unit (e.g. "2 eggs" → amount "2", unit "")

Schema:
{json.dumps(schema, indent=2)}

Recipe text:
{recipe_text[:6000]}"""


def parse_with_ollama(recipe_text: str) -> OllamaRecipe:
    prompt = build_ollama_prompt(recipe_text)
    last_error = None

    for attempt in range(OLLAMA_MAX_RETRIES):
        try:
            resp = requests.post(OLLAMA_URL, json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "format": "json",
                "stream": False,
            }, timeout=180)
            resp.raise_for_status()
            raw = resp.json().get("response", "")
            raw_json = json.loads(raw)
            return OllamaRecipe.model_validate(raw_json)
        except Exception as e:
            last_error = e
            continue

    raise RuntimeError(
        f"Ollama parsing failed after {OLLAMA_MAX_RETRIES} attempts. "
        f"Last error: {last_error}. Make sure Ollama is running: ollama run {OLLAMA_MODEL}"
    )


# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------

app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/nutrition")
def nutrition():
    """Return simplified USDA nutrition index for ingredient autocomplete."""
    path = os.path.join(os.path.dirname(__file__), "nutrition_data.json")
    with open(path) as f:
        data = json.load(f)
    entries = [
        {
            "id": e["id"],
            "aliases": e["aliases"],
            "unit": e["unit"],
            "kcal": e["kcal"],
            "protein": e["protein"],
            "carbs": e["carbs"],
            "fat": e["fat"],
        }
        for e in data.get("entries", [])
    ]
    return jsonify(entries)


@app.route("/parse", methods=["POST"])
def parse():
    data = request.get_json()
    source_type = data.get("source_type", "text")
    content = data.get("content", "")
    screenshot_b64 = data.get("screenshot_b64")

    try:
        if source_type == "url":
            recipe_text = fetch_url_text(content)
        else:
            recipe_text = content

        if not recipe_text.strip():
            return jsonify({"success": False, "error": "No recipe content provided."}), 400

        recipe = parse_with_ollama(recipe_text)
        converted = convert_ingredients_to_metric(recipe.ingredients)
        sanitized = sanitize_per_unit_macros(converted)
        with_lookup, updated_macros = apply_nutrition_lookup(sanitized, recipe.macros)
        normalized = normalize_ingredient_macros(with_lookup, updated_macros)
        recipe = recipe.model_copy(update={"ingredients": normalized, "macros": updated_macros})
        serving_data = compute_serving(recipe.macros, recipe.servings)

        response_data = recipe.model_dump()
        response_data.update(serving_data)
        if screenshot_b64:
            response_data["image_base64"] = screenshot_b64

        return jsonify({"success": True, "recipe": response_data})

    except ValueError as e:
        return jsonify({"success": False, "error": str(e)}), 400
    except RuntimeError as e:
        return jsonify({"success": False, "error": str(e)}), 502
    except requests.RequestException as e:
        return jsonify({"success": False, "error": f"Network error: {e}"}), 502
    except Exception as e:
        return jsonify({"success": False, "error": f"Unexpected error: {e}"}), 500


@app.route("/save", methods=["POST"])
def save():
    data = request.get_json()

    try:
        macros = Macros(
            calories=int(data["macros"]["calories"]),
            protein=float(data["macros"]["protein"]),
            carbs=float(data["macros"]["carbs"]),
            fat=float(data["macros"]["fat"]),
        )
        serving_data = compute_serving(macros, int(data.get("servings", 1)))

        # Strip per-unit macro fields from ingredients (ADR-001)
        clean_ingredients = [
            {"name": ing["name"], "amount": ing["amount"], "unit": ing["unit"]}
            for ing in data.get("ingredients", [])
        ]

        payload = {
            "title": data.get("title", ""),
            "description": data.get("description", ""),
            "category": data.get("category", "dinner"),
            "prep_time": data.get("prep_time"),
            "cook_time": data.get("cook_time"),
            "servings": int(data.get("servings", 1)),
            "macros": {
                "calories": macros.calories,
                "protein": macros.protein,
                "carbs": macros.carbs,
                "fat": macros.fat,
            },
            "ingredients": clean_ingredients,
            "instructions": data.get("instructions", []),
            "quantity_check_notes": data.get("quantity_check_notes", ""),
            **serving_data,
        }
        if "image_base64" in data and data["image_base64"]:
            payload["image_base64"] = data["image_base64"]

        if not SUPABASE_URL:
            return jsonify({"success": False, "error": "SUPABASE_EDGE_FUNCTION_URL not configured."}), 500

        resp = requests.post(
            SUPABASE_URL,
            json=payload,
            headers={"Authorization": f"Bearer {API_KEY}"},
            timeout=30,
        )
        resp.raise_for_status()
        return jsonify({"success": True})

    except requests.HTTPError as e:
        return jsonify({"success": False, "error": f"Supabase error {e.response.status_code}: {e.response.text[:200]}"}), 502
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


if __name__ == "__main__":
    app.run(port=7331, debug=False)

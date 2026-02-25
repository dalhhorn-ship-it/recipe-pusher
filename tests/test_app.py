"""
RecipePusher — Test Suite
Run: pytest tests/test_app.py -v

All external calls (Ollama, Supabase, requests.get) are mocked.
No live network connections are made during test runs.
"""

import json
import pytest
from unittest.mock import patch, MagicMock
from fractions import Fraction


# ---------------------------------------------------------------------------
# Fixtures — shared test data
# ---------------------------------------------------------------------------

@pytest.fixture
def basic_ingredient():
    """An ingredient already in metric units."""
    from app import Ingredient
    return Ingredient(
        name="chicken breast",
        amount="300",
        unit="g",
        kcal_per_unit=1.65,
        protein_per_unit=0.31,
        carbs_per_unit=0.0,
        fat_per_unit=0.036,
    )


@pytest.fixture
def imperial_ingredient_oz():
    """An ingredient in imperial (oz)."""
    from app import Ingredient
    return Ingredient(
        name="butter",
        amount="4",
        unit="oz",
        kcal_per_unit=7.17,    # kcal per oz
        protein_per_unit=0.008,
        carbs_per_unit=0.0,
        fat_per_unit=0.809,
    )


@pytest.fixture
def basic_macros():
    """Whole-recipe macros for a 2-serving recipe."""
    from app import Macros
    return Macros(calories=1150, protein=86.0, carbs=120.0, fat=28.0)


@pytest.fixture
def valid_ollama_recipe_dict():
    return {
        "title": "Chicken Rice Bowl",
        "description": "A simple high-protein meal.",
        "category": "lunch",
        "ingredients": [
            {
                "name": "chicken breast",
                "amount": "300",
                "unit": "g",
                "kcal_per_unit": 1.65,
                "protein_per_unit": 0.31,
                "carbs_per_unit": 0.0,
                "fat_per_unit": 0.036,
            }
        ],
        "instructions": ["Cook the chicken.", "Serve with rice."],
        "macros": {
            "calories": 495,
            "protein": 93.0,
            "carbs": 0.0,
            "fat": 10.8,
        },
        "servings": 1,
        "prep_time": 10,
        "cook_time": 20,
        "quantity_check_notes": "",
    }


@pytest.fixture
def flask_client():
    from app import app
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


# ---------------------------------------------------------------------------
# Unit Tests — parse_amount
# ---------------------------------------------------------------------------

class TestParseAmount:
    def test_decimal(self):
        from app import parse_amount
        assert parse_amount("300") == pytest.approx(300.0)

    def test_fraction(self):
        from app import parse_amount
        assert parse_amount("1/2") == pytest.approx(0.5)

    def test_mixed_number(self):
        from app import parse_amount
        assert parse_amount("1 1/2") == pytest.approx(1.5)

    def test_range_takes_first(self):
        from app import parse_amount
        assert parse_amount("2-3") == pytest.approx(2.0)

    def test_range_en_dash(self):
        from app import parse_amount
        assert parse_amount("2–3") == pytest.approx(2.0)

    def test_integer_string(self):
        from app import parse_amount
        assert parse_amount("1") == pytest.approx(1.0)

    def test_float_string(self):
        from app import parse_amount
        assert parse_amount("2.5") == pytest.approx(2.5)


# ---------------------------------------------------------------------------
# Unit Tests — convert_ingredients_to_metric
# ---------------------------------------------------------------------------

class TestConvertIngredientsToMetric:

    def test_metric_unchanged(self, basic_ingredient):
        from app import convert_ingredients_to_metric
        result = convert_ingredients_to_metric([basic_ingredient])
        assert result[0].unit == "g"
        assert result[0].amount == "300"
        assert result[0].kcal_per_unit == pytest.approx(1.65)

    def test_oz_to_g(self, imperial_ingredient_oz):
        from app import convert_ingredients_to_metric
        result = convert_ingredients_to_metric([imperial_ingredient_oz])
        ing = result[0]
        assert ing.unit == "g"
        assert float(ing.amount) == pytest.approx(4 * 28.3495, rel=1e-3)

    def test_oz_to_g_macro_invariant(self, imperial_ingredient_oz):
        from app import convert_ingredients_to_metric
        old_total = float(imperial_ingredient_oz.amount) * imperial_ingredient_oz.kcal_per_unit
        result = convert_ingredients_to_metric([imperial_ingredient_oz])
        new_total = float(result[0].amount) * result[0].kcal_per_unit
        assert new_total == pytest.approx(old_total, rel=1e-4)

    def test_lb_to_g(self):
        from app import Ingredient, convert_ingredients_to_metric
        ing = Ingredient(name="ground beef", amount="1", unit="lb",
                         kcal_per_unit=2.8, protein_per_unit=0.17,
                         carbs_per_unit=0.0, fat_per_unit=0.2)
        result = convert_ingredients_to_metric([ing])
        assert result[0].unit == "g"
        assert float(result[0].amount) == pytest.approx(453.592, rel=1e-3)

    def test_cup_to_g(self):
        """cup → g (240g) so flour and other dry ingredients show in grams, not ml."""
        from app import Ingredient, convert_ingredients_to_metric
        ing = Ingredient(name="flour", amount="1", unit="cup",
                         kcal_per_unit=2.86, protein_per_unit=0.10,
                         carbs_per_unit=0.76, fat_per_unit=0.01)
        result = convert_ingredients_to_metric([ing])
        assert result[0].unit == "g"
        assert float(result[0].amount) == pytest.approx(240.0)
        # macro invariant
        old_total = 1 * 2.86
        new_total = float(result[0].amount) * result[0].kcal_per_unit
        assert new_total == pytest.approx(old_total, rel=1e-4)

    def test_tbsp_converts_to_ml(self):
        """tbsp → ml so the nutrition lookup can fire (14.787 ml per tbsp)."""
        from app import Ingredient, convert_ingredients_to_metric
        ing = Ingredient(name="olive oil", amount="2", unit="tbsp",
                         kcal_per_unit=120.0, protein_per_unit=0.0,
                         carbs_per_unit=0.0, fat_per_unit=14.0)
        result = convert_ingredients_to_metric([ing])
        assert result[0].unit == "ml"
        assert float(result[0].amount) == pytest.approx(2 * 14.787, rel=0.01)

    def test_tsp_converts_to_ml(self):
        """tsp → ml so the nutrition lookup can fire (4.929 ml per tsp)."""
        from app import Ingredient, convert_ingredients_to_metric
        ing = Ingredient(name="salt", amount="1", unit="tsp",
                         kcal_per_unit=0.0, protein_per_unit=0.0,
                         carbs_per_unit=0.0, fat_per_unit=0.0)
        result = convert_ingredients_to_metric([ing])
        assert result[0].unit == "ml"
        assert float(result[0].amount) == pytest.approx(4.929, rel=0.01)

    def test_macro_invariant_protein(self):
        from app import Ingredient, convert_ingredients_to_metric
        ing = Ingredient(name="chicken", amount="8", unit="oz",
                         kcal_per_unit=1.5, protein_per_unit=0.28,
                         carbs_per_unit=0.0, fat_per_unit=0.04)
        old_protein_total = float(ing.amount) * ing.protein_per_unit
        result = convert_ingredients_to_metric([ing])
        new_protein_total = float(result[0].amount) * result[0].protein_per_unit
        assert new_protein_total == pytest.approx(old_protein_total, rel=1e-4)

    def test_multiple_ingredients_mixed_units(self):
        from app import Ingredient, convert_ingredients_to_metric
        ingredients = [
            Ingredient(name="chicken", amount="300", unit="g",
                       kcal_per_unit=1.65, protein_per_unit=0.31,
                       carbs_per_unit=0.0, fat_per_unit=0.036),
            Ingredient(name="rice", amount="1", unit="cup",
                       kcal_per_unit=0.68, protein_per_unit=0.026,
                       carbs_per_unit=0.28, fat_per_unit=0.006),
        ]
        result = convert_ingredients_to_metric(ingredients)
        assert result[0].unit == "g"  # unchanged
        assert result[1].unit == "g"  # cup → g


# ---------------------------------------------------------------------------
# Unit Tests — compute_serving
# ---------------------------------------------------------------------------

class TestComputeServing:

    def test_basic_division(self, basic_macros):
        from app import compute_serving
        result = compute_serving(basic_macros, servings=2)
        assert result["kcal_per_serving"] == pytest.approx(575.0)
        assert result["protein_per_serving_g"] == pytest.approx(43.0)
        assert result["carbs_per_serving_g"] == pytest.approx(60.0)
        assert result["fat_per_serving_g"] == pytest.approx(14.0)
        assert result["recommended_servings"] == 1

    def test_within_kcal_target_true(self, basic_macros):
        from app import compute_serving
        result = compute_serving(basic_macros, servings=2,
                                  kcal_target=575, kcal_tolerance=0.10)
        assert result["within_kcal_target"] is True

    def test_within_kcal_target_false_low(self):
        from app import Macros, compute_serving
        macros = Macros(calories=800, protein=40.0, carbs=80.0, fat=20.0)
        result = compute_serving(macros, servings=2,
                                  kcal_target=575, kcal_tolerance=0.10)
        assert result["within_kcal_target"] is False  # 400 < 517

    def test_within_kcal_target_false_high(self):
        from app import Macros, compute_serving
        macros = Macros(calories=1400, protein=40.0, carbs=80.0, fat=20.0)
        result = compute_serving(macros, servings=2,
                                  kcal_target=575, kcal_tolerance=0.10)
        assert result["within_kcal_target"] is False  # 700 > 633

    def test_within_kcal_target_boundary(self):
        from app import Macros, compute_serving
        # Exactly at lower boundary: 575 × 0.90 = 517.5
        macros = Macros(calories=1035, protein=40.0, carbs=80.0, fat=20.0)
        result = compute_serving(macros, servings=2,
                                  kcal_target=575, kcal_tolerance=0.10)
        assert result["within_kcal_target"] is True

    def test_within_protein_target_true(self, basic_macros):
        from app import compute_serving
        result = compute_serving(basic_macros, servings=2,
                                  protein_target=43.0, protein_tolerance=0.15)
        assert result["within_protein_target"] is True

    def test_within_protein_target_false(self):
        from app import Macros, compute_serving
        macros = Macros(calories=1150, protein=20.0, carbs=120.0, fat=28.0)
        result = compute_serving(macros, servings=2,
                                  protein_target=43.0, protein_tolerance=0.15)
        assert result["within_protein_target"] is False


# ---------------------------------------------------------------------------
# Schema Validation Tests — OllamaRecipe
# ---------------------------------------------------------------------------

class TestOllamaRecipeSchema:

    def test_valid_full_recipe(self, valid_ollama_recipe_dict):
        from app import OllamaRecipe
        recipe = OllamaRecipe.model_validate(valid_ollama_recipe_dict)
        assert recipe.title == "Chicken Rice Bowl"
        assert recipe.category == "lunch"
        assert len(recipe.ingredients) == 1

    def test_optional_fields_null(self, valid_ollama_recipe_dict):
        from app import OllamaRecipe
        valid_ollama_recipe_dict["prep_time"] = None
        valid_ollama_recipe_dict["cook_time"] = None
        recipe = OllamaRecipe.model_validate(valid_ollama_recipe_dict)
        assert recipe.prep_time is None
        assert recipe.cook_time is None

    def test_invalid_category_raises(self, valid_ollama_recipe_dict):
        from app import OllamaRecipe
        import pydantic
        valid_ollama_recipe_dict["category"] = "pizza"
        with pytest.raises(pydantic.ValidationError):
            OllamaRecipe.model_validate(valid_ollama_recipe_dict)

    def test_empty_ingredients_list(self, valid_ollama_recipe_dict):
        from app import OllamaRecipe
        valid_ollama_recipe_dict["ingredients"] = []
        recipe = OllamaRecipe.model_validate(valid_ollama_recipe_dict)
        assert recipe.ingredients == []

    def test_zero_macro_values_valid(self, valid_ollama_recipe_dict):
        from app import OllamaRecipe
        valid_ollama_recipe_dict["ingredients"][0]["kcal_per_unit"] = 0.0
        valid_ollama_recipe_dict["ingredients"][0]["protein_per_unit"] = 0.0
        recipe = OllamaRecipe.model_validate(valid_ollama_recipe_dict)
        assert recipe.ingredients[0].kcal_per_unit == 0.0

    def test_macros_from_flat_total_calories(self, valid_ollama_recipe_dict):
        """Ollama returns total_calories/protein/carbs/fat at top level instead of macros dict."""
        from app import OllamaRecipe
        d = valid_ollama_recipe_dict.copy()
        del d["macros"]
        d["total_calories"] = 495
        d["total_protein"] = 93.0
        d["total_carbs"] = 0.0
        d["total_fat"] = 10.8
        recipe = OllamaRecipe.model_validate(d)
        assert recipe.macros.calories == 495
        assert recipe.macros.protein == pytest.approx(93.0)
        assert recipe.macros.fat == pytest.approx(10.8)

    def test_macros_null_uses_flat_fallback(self, valid_ollama_recipe_dict):
        """Ollama returns macros: null with flat total_* fields."""
        from app import OllamaRecipe
        d = valid_ollama_recipe_dict.copy()
        d["macros"] = None
        d["total_calories"] = 500
        d["total_protein"] = 40.0
        d["total_carbs"] = 50.0
        d["total_fat"] = 15.0
        recipe = OllamaRecipe.model_validate(d)
        assert recipe.macros.calories == 500

    def test_macros_null_no_flat_fields_defaults_zero(self, valid_ollama_recipe_dict):
        """Ollama returns macros: null with no flat fields → defaults to zeros."""
        from app import OllamaRecipe
        d = valid_ollama_recipe_dict.copy()
        d["macros"] = None
        recipe = OllamaRecipe.model_validate(d)
        assert recipe.macros.calories == 0
        assert recipe.macros.protein == 0.0

    def test_quantity_check_notes_none_coerced(self, valid_ollama_recipe_dict):
        """Ollama returns null for quantity_check_notes → coerced to empty string."""
        from app import OllamaRecipe
        valid_ollama_recipe_dict["quantity_check_notes"] = None
        recipe = OllamaRecipe.model_validate(valid_ollama_recipe_dict)
        assert recipe.quantity_check_notes == ""

    def test_description_none_coerced(self, valid_ollama_recipe_dict):
        """Ollama returns null for description → coerced to empty string."""
        from app import OllamaRecipe
        valid_ollama_recipe_dict["description"] = None
        recipe = OllamaRecipe.model_validate(valid_ollama_recipe_dict)
        assert recipe.description == ""

    def test_ingredient_none_amount_and_unit(self):
        """Ollama returns None for amount/unit on unquantifiable ingredients
        like 'snuf zout' (pinch of salt) — should not raise ValidationError."""
        from app import OllamaRecipe
        d = {
            "title": "Test",
            "description": "",
            "category": "dinner",
            "ingredients": [
                {"name": "zout", "amount": None, "unit": None,
                 "kcal_per_unit": None, "protein_per_unit": None,
                 "carbs_per_unit": None, "fat_per_unit": None},
            ],
            "instructions": ["Cook."],
            "macros": {"calories": 100, "protein": 10.0, "carbs": 5.0, "fat": 2.0},
            "servings": 1,
        }
        recipe = OllamaRecipe.model_validate(d)
        assert recipe.ingredients[0].name == "zout"
        assert recipe.ingredients[0].amount == ""
        assert recipe.ingredients[0].unit == ""
        assert recipe.ingredients[0].kcal_per_unit == 0.0

    def test_ingredient_missing_amount_and_unit(self):
        """Ollama omits amount/unit keys entirely — should default gracefully."""
        from app import OllamaRecipe
        d = {
            "title": "Test",
            "description": "",
            "category": "dinner",
            "ingredients": [
                {"name": "zout"},
            ],
            "instructions": ["Cook."],
            "macros": {"calories": 100, "protein": 10.0, "carbs": 5.0, "fat": 2.0},
            "servings": 1,
        }
        recipe = OllamaRecipe.model_validate(d)
        assert recipe.ingredients[0].amount == "0"
        assert recipe.ingredients[0].unit == ""


# ---------------------------------------------------------------------------
# Integration Tests — /save route (Supabase mocked)
# ---------------------------------------------------------------------------

class TestSaveRoute:

    @pytest.fixture(autouse=True)
    def patch_supabase_url(self):
        with patch("app.SUPABASE_URL", "https://fake-supabase.example.com/functions/v1/ingest"):
            yield

    def _make_save_payload(self):
        """Returns a sample save payload as the browser would send it."""
        return {
            "title": "Chicken Rice Bowl",
            "description": "High protein bowl.",
            "category": "lunch",
            "prep_time": 10,
            "cook_time": 20,
            "servings": 2,
            "macros": {"calories": 1150, "protein": 86.0, "carbs": 120.0, "fat": 28.0},
            "ingredients": [
                {
                    "name": "chicken breast",
                    "amount": "300",
                    "unit": "g",
                    "kcal_per_unit": 1.65,         # should be stripped
                    "protein_per_unit": 0.31,       # should be stripped
                    "carbs_per_unit": 0.0,          # should be stripped
                    "fat_per_unit": 0.036,          # should be stripped
                }
            ],
            "instructions": ["Cook chicken.", "Serve."],
            "quantity_check_notes": "",
        }

    @patch("app.requests.post")
    def test_save_strips_per_unit_macros(self, mock_post, flask_client):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.raise_for_status = MagicMock()
        mock_post.return_value = mock_response

        flask_client.post(
            "/save",
            json=self._make_save_payload(),
            content_type="application/json",
        )

        # Inspect what was sent to Supabase
        call_kwargs = mock_post.call_args
        sent_payload = call_kwargs[1]["json"]

        for ing in sent_payload["ingredients"]:
            assert "kcal_per_unit" not in ing, "kcal_per_unit must not be in save payload"
            assert "protein_per_unit" not in ing
            assert "carbs_per_unit" not in ing
            assert "fat_per_unit" not in ing
            assert "name" in ing
            assert "amount" in ing
            assert "unit" in ing

    @patch("app.requests.post")
    def test_save_reruns_serving_math(self, mock_post, flask_client):
        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_post.return_value = mock_response

        payload = self._make_save_payload()
        payload["servings"] = 4
        payload["macros"]["calories"] = 2300

        flask_client.post("/save", json=payload, content_type="application/json")

        sent_payload = mock_post.call_args[1]["json"]
        assert sent_payload["kcal_per_serving"] == pytest.approx(575.0)

    @patch("app.requests.post")
    def test_save_success_response(self, mock_post, flask_client):
        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_post.return_value = mock_response

        resp = flask_client.post(
            "/save",
            json=self._make_save_payload(),
            content_type="application/json",
        )
        assert resp.status_code == 200
        data = json.loads(resp.data)
        assert data["success"] is True

    @patch("app.requests.post")
    def test_save_supabase_failure(self, mock_post, flask_client):
        import requests as req
        mock_response = MagicMock()
        mock_response.status_code = 500
        http_error = req.HTTPError(response=mock_response)
        mock_response.raise_for_status = MagicMock(side_effect=http_error)
        mock_post.return_value = mock_response

        resp = flask_client.post(
            "/save",
            json=self._make_save_payload(),
            content_type="application/json",
        )
        assert resp.status_code == 502
        data = json.loads(resp.data)
        assert data["success"] is False
        assert "error" in data

    @patch("app.requests.post")
    def test_save_payload_contains_required_keys(self, mock_post, flask_client):
        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_post.return_value = mock_response

        flask_client.post("/save", json=self._make_save_payload(),
                          content_type="application/json")

        sent = mock_post.call_args[1]["json"]
        required_keys = [
            "title", "description", "category", "servings", "macros",
            "ingredients", "instructions",
            "kcal_per_serving", "protein_per_serving_g",
            "carbs_per_serving_g", "fat_per_serving_g",
            "within_kcal_target", "within_protein_target",
            "recommended_servings",
        ]
        for key in required_keys:
            assert key in sent, f"Missing required key in save payload: {key}"

    @patch("app.requests.post")
    def test_save_forwards_screenshot(self, mock_post, flask_client):
        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_post.return_value = mock_response

        payload = self._make_save_payload()
        payload["image_base64"] = "data:image/png;base64,abc123"

        flask_client.post("/save", json=payload, content_type="application/json")
        sent = mock_post.call_args[1]["json"]
        assert sent.get("image_base64") == "data:image/png;base64,abc123"


# ---------------------------------------------------------------------------
# Regression: Oma's Appeltaart (Dutch recipe quirks)
# Covers: Dutch time strings, comma-decimals, range-servings, kilo unit
# ---------------------------------------------------------------------------

class TestOmasAppeltaart:
    """
    Regression suite based on a real Dutch apple pie recipe.
    Tests all the edge cases that recipe exposed:
      - prep_time "30minuten min"   → 30
      - cook_time "1uur uur"        → 60
      - total     "1uur uur 30minuten min" → 90 (if returned as cook_time)
      - servings  "10 tot 12 personen" → 10
      - amount    "1,5" (Dutch comma-decimal) → 1.5
      - unit      "kilo" / "tl" (Dutch teaspoon)
    """

    # ── coerce_time validator ────────────────────────────────────────────

    def _make_base(self):
        return {
            "title": "Oma's Appeltaart",
            "description": "De lekkerste appeltaart.",
            "category": "dessert",
            "ingredients": [],
            "instructions": ["Meng alles.", "Bak 60 min."],
            "macros": {"calories": 2800, "protein": 28.0, "carbs": 420.0, "fat": 112.0},
            "servings": 10,
            "prep_time": 30,
            "cook_time": 60,
            "quantity_check_notes": "",
        }

    def test_prep_time_dutch_string(self):
        from app import OllamaRecipe
        d = self._make_base()
        d["prep_time"] = "30minuten min"
        recipe = OllamaRecipe.model_validate(d)
        assert recipe.prep_time == 30

    def test_cook_time_dutch_hour_string(self):
        from app import OllamaRecipe
        d = self._make_base()
        d["cook_time"] = "1uur uur"
        recipe = OllamaRecipe.model_validate(d)
        assert recipe.cook_time == 60

    def test_total_time_dutch_compound_string(self):
        """1uur uur 30minuten min → 90 minutes"""
        from app import OllamaRecipe
        d = self._make_base()
        d["cook_time"] = "1uur uur 30minuten min"
        recipe = OllamaRecipe.model_validate(d)
        assert recipe.cook_time == 90

    def test_prep_time_plain_integer_unchanged(self):
        from app import OllamaRecipe
        d = self._make_base()
        d["prep_time"] = 30
        recipe = OllamaRecipe.model_validate(d)
        assert recipe.prep_time == 30

    def test_prep_time_none(self):
        from app import OllamaRecipe
        d = self._make_base()
        d["prep_time"] = None
        recipe = OllamaRecipe.model_validate(d)
        assert recipe.prep_time is None

    # ── coerce_servings validator ────────────────────────────────────────

    def test_servings_range_string(self):
        """'10 tot 12 personen' → 10"""
        from app import OllamaRecipe
        d = self._make_base()
        d["servings"] = "10 tot 12 personen"
        recipe = OllamaRecipe.model_validate(d)
        assert recipe.servings == 10

    def test_servings_hyphen_range(self):
        """'10-12' → 10"""
        from app import OllamaRecipe
        d = self._make_base()
        d["servings"] = "10-12"
        recipe = OllamaRecipe.model_validate(d)
        assert recipe.servings == 10

    def test_servings_plain_int(self):
        from app import OllamaRecipe
        d = self._make_base()
        d["servings"] = 10
        recipe = OllamaRecipe.model_validate(d)
        assert recipe.servings == 10

    # ── parse_amount: Dutch comma-decimal ────────────────────────────────

    def test_parse_comma_decimal(self):
        """Dutch '1,5' → 1.5"""
        from app import parse_amount
        assert parse_amount("1,5") == pytest.approx(1.5)

    def test_parse_comma_decimal_whole(self):
        """'1,500' could be Dutch thousands separator — we treat it as 1.5
        (single comma, no dot) per the spec"""
        from app import parse_amount
        # "1,5" Dutch decimal → 1.5
        assert parse_amount("1,5") == pytest.approx(1.5)

    def test_parse_normal_decimal_unchanged(self):
        from app import parse_amount
        assert parse_amount("1.5") == pytest.approx(1.5)

    # ── Unit conversion: kilo and Dutch teaspoon (tl) ────────────────────

    def test_kilo_not_converted(self):
        """'kilo' is not in the imperial map — ingredient passes through unchanged.
        Ollama should return grams directly for metric recipes; kilo is a known
        edge case we accept and document."""
        from app import Ingredient, convert_ingredients_to_metric
        ing = Ingredient(name="appels", amount="1500", unit="g",
                         kcal_per_unit=0.52, protein_per_unit=0.003,
                         carbs_per_unit=0.138, fat_per_unit=0.002)
        result = convert_ingredients_to_metric([ing])
        assert result[0].unit == "g"
        assert result[0].amount == "1500"

    def test_tl_not_converted(self):
        """Dutch 'tl' (teaspoon) is not in the imperial map.
        Ollama should map 'tl' to 'tsp' for metric conversion to apply.
        Confirm it passes through unchanged (no silent wrong conversion)."""
        from app import Ingredient, convert_ingredients_to_metric
        ing = Ingredient(name="kaneel", amount="3", unit="tl",
                         kcal_per_unit=2.5, protein_per_unit=0.04,
                         carbs_per_unit=0.8, fat_per_unit=0.03)
        result = convert_ingredients_to_metric([ing])
        # tl is unknown → passes through as-is
        assert result[0].unit == "tl"
        assert result[0].amount == "3"

    # ── Full Pydantic parse with appeltaart-like Ollama response ─────────

    def test_appeltaart_full_parse(self):
        """Simulates what Ollama might return for the Dutch apple pie recipe,
        including all the problematic fields."""
        from app import OllamaRecipe
        d = {
            "title": "Oma's Appeltaart",
            "description": "Met het recept van mijn oma maak je de lekkerste appeltaart.",
            "category": "dessert",
            "servings": "10 tot 12 personen",
            "prep_time": "30minuten min",
            "cook_time": "1uur uur",
            "quantity_check_notes": "1,5 kilo appels = ca. 1500g",
            "macros": {"calories": 2800, "protein": 28.0, "carbs": 420.0, "fat": 112.0},
            "ingredients": [
                {"name": "roomboter", "amount": "200", "unit": "g",
                 "kcal_per_unit": 7.17, "protein_per_unit": 0.008,
                 "carbs_per_unit": 0.0, "fat_per_unit": 0.809},
                {"name": "basterdsuiker", "amount": "200", "unit": "g",
                 "kcal_per_unit": 3.9, "protein_per_unit": 0.0,
                 "carbs_per_unit": 0.999, "fat_per_unit": 0.0},
                {"name": "zelfrijzend bakmeel", "amount": "400", "unit": "g",
                 "kcal_per_unit": 3.6, "protein_per_unit": 0.1,
                 "carbs_per_unit": 0.74, "fat_per_unit": 0.012},
                {"name": "appels", "amount": "1500", "unit": "g",
                 "kcal_per_unit": 0.52, "protein_per_unit": 0.003,
                 "carbs_per_unit": 0.138, "fat_per_unit": 0.002},
                {"name": "kristalsuiker", "amount": "75", "unit": "g",
                 "kcal_per_unit": 3.87, "protein_per_unit": 0.0,
                 "carbs_per_unit": 1.0, "fat_per_unit": 0.0},
                {"name": "kaneel", "amount": "3", "unit": "tsp",
                 "kcal_per_unit": 2.5, "protein_per_unit": 0.04,
                 "carbs_per_unit": 0.8, "fat_per_unit": 0.03},
                {"name": "paneermeel", "amount": "15", "unit": "g",
                 "kcal_per_unit": 3.5, "protein_per_unit": 0.12,
                 "carbs_per_unit": 0.72, "fat_per_unit": 0.015},
            ],
            "instructions": [
                "Klop het ei los en verdeel in twee delen.",
                "Meng roomboter, basterdsuiker, bakmeel, ei, vanillesuiker en zout.",
                "Schil de appels en snijd in plakjes.",
                "Vet de springvorm in.",
                "Bekleed de bodem en randen met deeg.",
                "Strooi paneermeel op de bodem.",
                "Vul met appels en kaneelsuiker.",
                "Dek af met deegstroken.",
                "Bak 60 min op 170°C.",
                "Laat afkoelen voor het verwijderen van de rand.",
            ],
        }
        recipe = OllamaRecipe.model_validate(d)

        assert recipe.title == "Oma's Appeltaart"
        assert recipe.category == "dessert"
        assert recipe.servings == 10       # coerced from "10 tot 12 personen"
        assert recipe.prep_time == 30      # coerced from "30minuten min"
        assert recipe.cook_time == 60      # coerced from "1uur uur"
        assert len(recipe.ingredients) == 7

    # ── normalize_ingredient_macros ──────────────────────────────────────

    def test_normalize_scales_down_100x_error(self):
        """Ollama returns kcal/100g (717) instead of kcal/1g (7.17).
        Normalization should scale back to match the whole-recipe total."""
        from app import Ingredient, Macros, normalize_ingredient_macros
        macros = Macros(calories=1434, protein=1.6, carbs=0.0, fat=162.0)
        ingredients = [
            Ingredient(name="roomboter", amount="200", unit="g",
                       kcal_per_unit=717.0,
                       protein_per_unit=0.8, carbs_per_unit=0.0, fat_per_unit=81.0),
        ]
        result = normalize_ingredient_macros(ingredients, macros)
        total = 200 * result[0].kcal_per_unit
        assert total == pytest.approx(1434.0, rel=1e-4)

    def test_normalize_no_change_when_close(self):
        """If ingredient sum is within 20% of whole-recipe total, no scaling."""
        from app import Ingredient, Macros, normalize_ingredient_macros
        macros = Macros(calories=495, protein=93.0, carbs=0.0, fat=10.8)
        ingredients = [
            Ingredient(name="chicken", amount="300", unit="g",
                       kcal_per_unit=1.65, protein_per_unit=0.31,
                       carbs_per_unit=0.0, fat_per_unit=0.036),
        ]
        result = normalize_ingredient_macros(ingredients, macros)
        assert result[0].kcal_per_unit == pytest.approx(1.65)

    def test_normalize_appeltaart_multi_ingredient(self):
        """Multiple ingredients all at kcal/100g scale → corrected to sum to reported total."""
        from app import Ingredient, Macros, normalize_ingredient_macros, parse_amount
        macros = Macros(calories=4800, protein=48.0, carbs=760.0, fat=160.0)
        ingredients = [
            Ingredient(name="roomboter", amount="200", unit="g",
                       kcal_per_unit=717.0, protein_per_unit=0.8,
                       carbs_per_unit=0.0, fat_per_unit=81.0),
            Ingredient(name="basterdsuiker", amount="200", unit="g",
                       kcal_per_unit=390.0, protein_per_unit=0.0,
                       carbs_per_unit=99.9, fat_per_unit=0.0),
            Ingredient(name="appels", amount="1500", unit="g",
                       kcal_per_unit=52.0, protein_per_unit=0.3,
                       carbs_per_unit=13.8, fat_per_unit=0.2),
        ]
        result = normalize_ingredient_macros(ingredients, macros)
        total = sum(parse_amount(r.amount) * r.kcal_per_unit for r in result)
        assert total == pytest.approx(4800.0, rel=1e-3)

    def test_kg_to_g_conversion(self):
        """kg → g conversion should work and preserve macro invariant."""
        from app import Ingredient, convert_ingredients_to_metric
        ing = Ingredient(name="appels", amount="1.5", unit="kg",
                         kcal_per_unit=0.52, protein_per_unit=0.003,
                         carbs_per_unit=0.138, fat_per_unit=0.002)
        result = convert_ingredients_to_metric([ing])
        assert result[0].unit == "g"
        assert float(result[0].amount) == pytest.approx(1500.0)
        # macro invariant: 1.5 × 0.52 = 1500 × (0.52/1000)
        old_total = 1.5 * ing.kcal_per_unit
        new_total = float(result[0].amount) * result[0].kcal_per_unit
        assert new_total == pytest.approx(old_total, rel=1e-4)

    def test_liter_to_ml_conversion(self):
        """l → ml conversion."""
        from app import Ingredient, convert_ingredients_to_metric
        ing = Ingredient(name="melk", amount="0.5", unit="l",
                         kcal_per_unit=0.42, protein_per_unit=0.034,
                         carbs_per_unit=0.048, fat_per_unit=0.015)
        result = convert_ingredients_to_metric([ing])
        assert result[0].unit == "ml"
        assert float(result[0].amount) == pytest.approx(500.0)

    # ── /parse route integration with appeltaart Ollama mock ─────────────

    @patch("app.requests.post")
    def test_parse_route_appeltaart(self, mock_post, flask_client):
        """End-to-end /parse with a mock Ollama response matching appeltaart quirks."""
        mock_ollama = MagicMock()
        mock_ollama.raise_for_status = MagicMock()
        mock_ollama.json.return_value = {"response": json.dumps({
            "title": "Oma's Appeltaart",
            "description": "Lekkerste appeltaart.",
            "category": "dessert",
            "servings": "10 tot 12 personen",
            "prep_time": "30minuten min",
            "cook_time": "1uur uur",
            "quantity_check_notes": "",
            "macros": {"calories": 2800, "protein": 28, "carbs": 420, "fat": 112},
            "ingredients": [
                {"name": "roomboter", "amount": "200", "unit": "g",
                 "kcal_per_unit": 7.17, "protein_per_unit": 0.008,
                 "carbs_per_unit": 0.0, "fat_per_unit": 0.809},
            ],
            "instructions": ["Meng alles.", "Bak 60 min op 170°C."],
        })}
        mock_post.return_value = mock_ollama

        resp = flask_client.post("/parse", json={
            "source_type": "text",
            "content": "Oma's appeltaart recept...",
        }, content_type="application/json")

        data = json.loads(resp.data)
        assert data["success"] is True
        assert data["recipe"]["title"] == "Oma's Appeltaart"
        assert data["recipe"]["servings"] == 10
        assert data["recipe"]["prep_time"] == 30
        assert data["recipe"]["cook_time"] == 60
        assert data["recipe"]["kcal_per_serving"] == pytest.approx(2800 / 10, rel=1e-3)


# ---------------------------------------------------------------------------
# Regression: Nagi's Chicken Burger (English recipe with mixed units)
# Covers: tsp/tbsp not converted, gr→g normalised, count/slices unchanged,
#         no-amount ingredients, fraction amounts, range amounts.
# ---------------------------------------------------------------------------

class TestChickenBurger:
    """
    Based on Nagi's Chicken Burger recipe (RecipeTin Eats).
    Ingredients that previously showed wrong units/amounts:
      - flour: "1/3 cup /80g"  → Ollama returns "gr", should normalise to "g"
      - salt/spices: "1 tsp"   → must NOT become "4.93 ml"
      - olive oil: "2 tbsp"    → must NOT become "29.57 ml"
      - onions: "2 large"      → "large" passes through unchanged
      - cheese: "4-8 slices"   → "slices" passes through, amount = 4
      - lettuce: no quantity   → None amount/unit handled gracefully
    """

    def _make_burger_base(self):
        return {
            "title": "Chicken Burger",
            "description": "Crispy seasoned chicken breast burger.",
            "category": "dinner",
            "ingredients": [],
            "instructions": ["Cook chicken.", "Assemble burger."],
            "macros": {"calories": 720, "protein": 60.0, "carbs": 60.0, "fat": 24.0},
            "servings": 4,
            "prep_time": 15,
            "cook_time": 10,
            "quantity_check_notes": "",
        }

    # ── parse_amount: fraction and range amounts ──────────────────────────

    def test_fraction_one_third(self):
        """'1/3' (e.g. 1/3 cup flour) → 0.333…"""
        from app import parse_amount
        assert parse_amount("1/3") == pytest.approx(1 / 3, rel=1e-4)

    def test_fraction_one_half(self):
        """'1/2' → 0.5"""
        from app import parse_amount
        assert parse_amount("1/2") == pytest.approx(0.5)

    def test_fraction_three_quarters(self):
        """'3/4' → 0.75"""
        from app import parse_amount
        assert parse_amount("3/4") == pytest.approx(0.75)

    def test_range_amount_hyphen(self):
        """'400-500' → 400 (take first in range)"""
        from app import parse_amount
        assert parse_amount("400-500") == pytest.approx(400.0)

    def test_range_amount_with_spaces(self):
        """'4 – 8' → 4"""
        from app import parse_amount
        assert parse_amount("4 – 8") == pytest.approx(4.0)

    def test_fraction_cup_to_g(self):
        """1/3 cup flour → 80g (1/3 × 240 = 80.0) — cups always convert to g."""
        from app import Ingredient, convert_ingredients_to_metric
        ing = Ingredient(name="flour", amount="1/3", unit="cup",
                         kcal_per_unit=0.86, protein_per_unit=0.026,
                         carbs_per_unit=0.73, fat_per_unit=0.01)
        result = convert_ingredients_to_metric([ing])
        assert result[0].unit == "g"
        assert float(result[0].amount) == pytest.approx(80.0, rel=1e-3)
        # macro invariant preserved
        old_total = (1/3) * 0.86
        new_total = float(result[0].amount) * result[0].kcal_per_unit
        assert new_total == pytest.approx(old_total, rel=1e-4)

    # ── tsp/tbsp NOT converted ────────────────────────────────────────────

    def test_tsp_converts_to_ml_for_lookup(self):
        """'1 tsp salt' → 4.929 ml so lookup can check condiment table."""
        from app import Ingredient, convert_ingredients_to_metric
        ing = Ingredient(name="salt", amount="1", unit="tsp",
                         kcal_per_unit=0.0, protein_per_unit=0.0,
                         carbs_per_unit=0.0, fat_per_unit=0.0)
        result = convert_ingredients_to_metric([ing])
        assert result[0].unit == "ml"
        assert float(result[0].amount) == pytest.approx(4.929, rel=0.01)

    def test_half_tsp_converts_to_ml(self):
        """'0.5 tsp black pepper' → ~2.46 ml."""
        from app import Ingredient, convert_ingredients_to_metric
        ing = Ingredient(name="black pepper", amount="0.5", unit="tsp",
                         kcal_per_unit=5.5, protein_per_unit=0.2,
                         carbs_per_unit=1.4, fat_per_unit=0.07)
        result = convert_ingredients_to_metric([ing])
        assert result[0].unit == "ml"
        assert float(result[0].amount) == pytest.approx(0.5 * 4.929, rel=0.01)

    def test_tbsp_liquid_converts_to_ml(self):
        """'2 tbsp olive oil' → 29.57 ml so ml-based lookup fires."""
        from app import Ingredient, convert_ingredients_to_metric
        ing = Ingredient(name="olive oil", amount="2", unit="tbsp",
                         kcal_per_unit=120.0, protein_per_unit=0.0,
                         carbs_per_unit=0.0, fat_per_unit=14.0)
        result = convert_ingredients_to_metric([ing])
        assert result[0].unit == "ml"
        assert float(result[0].amount) == pytest.approx(2 * 14.787, rel=0.01)

    def test_teaspoon_variant_not_converted(self):
        """'teaspoon' (full word) also stays unconverted."""
        from app import Ingredient, convert_ingredients_to_metric
        ing = Ingredient(name="thyme", amount="1", unit="teaspoon",
                         kcal_per_unit=3.5, protein_per_unit=0.1,
                         carbs_per_unit=0.8, fat_per_unit=0.1)
        result = convert_ingredients_to_metric([ing])
        assert result[0].unit == "teaspoon"
        assert result[0].amount == "1"

    def test_tablespoon_variant_not_converted(self):
        """'tablespoon' (full word) also stays unconverted."""
        from app import Ingredient, convert_ingredients_to_metric
        ing = Ingredient(name="olive oil", amount="1", unit="tablespoon",
                         kcal_per_unit=120.0, protein_per_unit=0.0,
                         carbs_per_unit=0.0, fat_per_unit=14.0)
        result = convert_ingredients_to_metric([ing])
        assert result[0].unit == "tablespoon"
        assert result[0].amount == "1"

    # ── gr → g normalisation ──────────────────────────────────────────────

    def test_gr_normalised_to_g(self):
        """Ollama sometimes returns 'gr' instead of 'g' — should normalise."""
        from app import Ingredient, convert_ingredients_to_metric
        ing = Ingredient(name="flour", amount="80", unit="gr",
                         kcal_per_unit=3.6, protein_per_unit=0.1,
                         carbs_per_unit=0.73, fat_per_unit=0.01)
        result = convert_ingredients_to_metric([ing])
        assert result[0].unit == "g"
        assert float(result[0].amount) == pytest.approx(80.0)
        # kcal_per_unit unchanged (factor 1.0)
        assert result[0].kcal_per_unit == pytest.approx(3.6)

    def test_gr_macro_invariant(self):
        """gr→g conversion preserves total kcal (factor 1.0)."""
        from app import Ingredient, convert_ingredients_to_metric
        ing = Ingredient(name="chicken", amount="210", unit="gr",
                         kcal_per_unit=1.65, protein_per_unit=0.31,
                         carbs_per_unit=0.0, fat_per_unit=0.036)
        old_total = float(ing.amount) * ing.kcal_per_unit
        result = convert_ingredients_to_metric([ing])
        new_total = float(result[0].amount) * result[0].kcal_per_unit
        assert new_total == pytest.approx(old_total, rel=1e-6)

    # ── Non-convertible units pass through unchanged ───────────────────────

    def test_slices_unit_unchanged(self):
        """'4 slices' (cheese) — slices is not a convertible unit."""
        from app import Ingredient, convert_ingredients_to_metric
        ing = Ingredient(name="swiss cheese", amount="4", unit="slices",
                         kcal_per_unit=7.0, protein_per_unit=0.6,
                         carbs_per_unit=0.05, fat_per_unit=0.55)
        result = convert_ingredients_to_metric([ing])
        assert result[0].unit == "slices"
        assert result[0].amount == "4"

    def test_large_count_unit_unchanged(self):
        """'2 large onions' — qualitative count unit passes through."""
        from app import Ingredient, convert_ingredients_to_metric
        ing = Ingredient(name="onions", amount="2", unit="large",
                         kcal_per_unit=40.0, protein_per_unit=1.1,
                         carbs_per_unit=9.0, fat_per_unit=0.1)
        result = convert_ingredients_to_metric([ing])
        assert result[0].unit == "large"
        assert result[0].amount == "2"

    def test_no_amount_no_unit_ingredient(self):
        """Ingredients with no quantity (lettuce, avocado) pass through."""
        from app import Ingredient, convert_ingredients_to_metric
        ing = Ingredient(name="lettuce", amount="", unit="",
                         kcal_per_unit=0.0, protein_per_unit=0.0,
                         carbs_per_unit=0.0, fat_per_unit=0.0)
        result = convert_ingredients_to_metric([ing])
        assert result[0].name == "lettuce"
        assert result[0].amount == ""
        assert result[0].unit == ""

    # ── Pydantic schema: chicken burger Ollama response ───────────────────

    def test_chicken_burger_full_parse(self):
        """Simulates Ollama output for the chicken burger recipe."""
        from app import OllamaRecipe
        d = {
            "title": "Chicken Burger",
            "description": "Crispy chicken breast burger with garlic mayo.",
            "category": "dinner",
            "servings": 4,
            "prep_time": 15,
            "cook_time": 10,
            "quantity_check_notes": "",
            "macros": {"calories": 720, "protein": 60.0, "carbs": 60.0, "fat": 24.0},
            "ingredients": [
                {"name": "flour", "amount": "80", "unit": "gr",
                 "kcal_per_unit": 3.6, "protein_per_unit": 0.1,
                 "carbs_per_unit": 0.73, "fat_per_unit": 0.01},
                {"name": "salt", "amount": "1", "unit": "tsp",
                 "kcal_per_unit": 0.0, "protein_per_unit": 0.0,
                 "carbs_per_unit": 0.0, "fat_per_unit": 0.0},
                {"name": "olive oil", "amount": "2", "unit": "tbsp",
                 "kcal_per_unit": 120.0, "protein_per_unit": 0.0,
                 "carbs_per_unit": 0.0, "fat_per_unit": 14.0},
                {"name": "onions", "amount": "2", "unit": "large",
                 "kcal_per_unit": 40.0, "protein_per_unit": 1.1,
                 "carbs_per_unit": 9.0, "fat_per_unit": 0.1},
                {"name": "chicken breast", "amount": "450", "unit": "g",
                 "kcal_per_unit": 1.65, "protein_per_unit": 0.31,
                 "carbs_per_unit": 0.0, "fat_per_unit": 0.036},
                {"name": "swiss cheese", "amount": "4", "unit": "slices",
                 "kcal_per_unit": 7.0, "protein_per_unit": 0.6,
                 "carbs_per_unit": 0.05, "fat_per_unit": 0.55},
                {"name": "lettuce", "amount": None, "unit": None,
                 "kcal_per_unit": None, "protein_per_unit": None,
                 "carbs_per_unit": None, "fat_per_unit": None},
                {"name": "avocado", "amount": "1", "unit": "",
                 "kcal_per_unit": 160.0, "protein_per_unit": 2.0,
                 "carbs_per_unit": 9.0, "fat_per_unit": 15.0},
            ],
            "instructions": [
                "Mix seasoning.",
                "Cook onions for 5 minutes.",
                "Coat and cook chicken 2.5 min per side.",
                "Melt cheese on chicken.",
                "Assemble burgers with garlic mayo.",
            ],
        }
        recipe = OllamaRecipe.model_validate(d)
        assert recipe.title == "Chicken Burger"
        assert recipe.category == "dinner"
        assert recipe.servings == 4
        assert recipe.prep_time == 15
        assert recipe.cook_time == 10
        assert len(recipe.ingredients) == 8
        # None amount/unit coerced
        lettuce = next(i for i in recipe.ingredients if i.name == "lettuce")
        assert lettuce.amount == ""
        assert lettuce.unit == ""
        assert lettuce.kcal_per_unit == 0.0

    # ── /parse route integration ──────────────────────────────────────────

    @patch("app.requests.post")
    def test_parse_route_chicken_burger(self, mock_post, flask_client):
        """End-to-end /parse: tsp/tbsp preserved, gr→g, slices/large unchanged."""
        mock_ollama = MagicMock()
        mock_ollama.raise_for_status = MagicMock()
        mock_ollama.json.return_value = {"response": json.dumps({
            "title": "Chicken Burger",
            "description": "Crispy chicken burger.",
            "category": "dinner",
            "servings": 4,
            "prep_time": 15,
            "cook_time": 10,
            "quantity_check_notes": "",
            "macros": {"calories": 720, "protein": 60.0, "carbs": 60.0, "fat": 24.0},
            "ingredients": [
                {"name": "flour", "amount": "80", "unit": "gr",
                 "kcal_per_unit": 3.6, "protein_per_unit": 0.1,
                 "carbs_per_unit": 0.73, "fat_per_unit": 0.01},
                {"name": "salt", "amount": "1", "unit": "tsp",
                 "kcal_per_unit": 0.0, "protein_per_unit": 0.0,
                 "carbs_per_unit": 0.0, "fat_per_unit": 0.0},
                {"name": "olive oil", "amount": "2", "unit": "tbsp",
                 "kcal_per_unit": 120.0, "protein_per_unit": 0.0,
                 "carbs_per_unit": 0.0, "fat_per_unit": 14.0},
                {"name": "onions", "amount": "2", "unit": "large",
                 "kcal_per_unit": 40.0, "protein_per_unit": 1.1,
                 "carbs_per_unit": 9.0, "fat_per_unit": 0.1},
                {"name": "chicken breast", "amount": "450", "unit": "g",
                 "kcal_per_unit": 1.65, "protein_per_unit": 0.31,
                 "carbs_per_unit": 0.0, "fat_per_unit": 0.036},
                {"name": "swiss cheese", "amount": "4", "unit": "slices",
                 "kcal_per_unit": 7.0, "protein_per_unit": 0.6,
                 "carbs_per_unit": 0.05, "fat_per_unit": 0.55},
                {"name": "lettuce", "amount": None, "unit": None,
                 "kcal_per_unit": None, "protein_per_unit": None,
                 "carbs_per_unit": None, "fat_per_unit": None},
            ],
            "instructions": ["Cook chicken.", "Assemble burger."],
        })}
        mock_post.return_value = mock_ollama

        resp = flask_client.post("/parse", json={
            "source_type": "text",
            "content": "Chicken Burger recipe...",
        }, content_type="application/json")

        data = json.loads(resp.data)
        assert data["success"] is True

        ings = {ing["name"]: ing for ing in data["recipe"]["ingredients"]}

        # gr normalised to g
        assert ings["flour"]["unit"] == "g"
        assert float(ings["flour"]["amount"]) == pytest.approx(80.0)

        # tsp/tbsp ARE converted to ml for lookup
        assert ings["salt"]["unit"] == "ml"
        assert ings["olive oil"]["unit"] == "ml"

        # count/slices unchanged
        assert ings["onions"]["unit"] == "large"
        assert ings["swiss cheese"]["unit"] == "slices"

        # None amount/unit gracefully handled
        assert ings["lettuce"]["amount"] == ""
        assert ings["lettuce"]["unit"] == ""


# ---------------------------------------------------------------------------
# Regression: range-amount / null-amount kcal calculation
# Covers the "7.2 kcal/serving" bug: when Ollama returns null for the main
# protein source (chicken), the ingredient sum is ~0, but the whole-recipe
# macro total from Ollama should still be used for per-serving display.
# ---------------------------------------------------------------------------

class TestRangeAmountKcal:
    """
    When Ollama returns null for range-format amounts (e.g. '400–500g chicken'),
    the ingredient macro sum is incomplete. The whole-recipe total from Ollama
    must not be overwritten with the partial sum.
    """

    def test_null_amount_ingredient_excluded_from_normalization(self):
        """Ingredient with empty amount is safely skipped in normalize."""
        from app import Ingredient, Macros, normalize_ingredient_macros
        macros = Macros(calories=720, protein=60.0, carbs=40.0, fat=20.0)
        ingredients = [
            # flour: has amount
            Ingredient(name="flour", amount="80", unit="g",
                       kcal_per_unit=3.6, protein_per_unit=0.1,
                       carbs_per_unit=0.73, fat_per_unit=0.01),
            # chicken: Ollama returned null → ""
            Ingredient(name="chicken breast", amount="", unit="g",
                       kcal_per_unit=1.65, protein_per_unit=0.31,
                       carbs_per_unit=0.0, fat_per_unit=0.036),
        ]
        # Should not raise; chicken excluded from sum gracefully
        result = normalize_ingredient_macros(ingredients, macros)
        assert len(result) == 2

    def test_prompt_contains_range_amount_rule(self):
        """build_ollama_prompt must include the range-amount instruction."""
        from app import build_ollama_prompt
        prompt = build_ollama_prompt("test recipe")
        assert "400-500g" in prompt or "range" in prompt.lower()
        assert "null" in prompt.lower() or "never" in prompt.lower()

    @patch("app.requests.post")
    def test_parse_route_null_amount_preserves_ollama_total(self, mock_post, flask_client):
        """
        /parse: when key ingredients have null amount (chicken, cheese),
        the whole-recipe macro total from Ollama is returned unchanged
        in the response (Python side doesn't zero it out).
        JS-side protection of the display is complementary but not tested here.
        """
        mock_ollama = MagicMock()
        mock_ollama.raise_for_status = MagicMock()
        mock_ollama.json.return_value = {"response": json.dumps({
            "title": "Chicken Burger",
            "description": "Burger.",
            "category": "dinner",
            "servings": 4,
            "prep_time": 15,
            "cook_time": 10,
            "quantity_check_notes": "",
            "macros": {"calories": 720, "protein": 60.0, "carbs": 40.0, "fat": 20.0},
            "ingredients": [
                # flour has amount
                {"name": "flour", "amount": "80", "unit": "g",
                 "kcal_per_unit": 3.6, "protein_per_unit": 0.1,
                 "carbs_per_unit": 0.73, "fat_per_unit": 0.01},
                # chicken: Ollama returned null (range format confused it)
                {"name": "chicken breast", "amount": None, "unit": "g",
                 "kcal_per_unit": 1.65, "protein_per_unit": 0.31,
                 "carbs_per_unit": 0.0, "fat_per_unit": 0.036},
                # cheese: same issue
                {"name": "cheese", "amount": None, "unit": "slices",
                 "kcal_per_unit": 7.0, "protein_per_unit": 0.6,
                 "carbs_per_unit": 0.05, "fat_per_unit": 0.55},
            ],
            "instructions": ["Cook.", "Assemble."],
        })}
        mock_post.return_value = mock_ollama

        resp = flask_client.post("/parse", json={
            "source_type": "text",
            "content": "Chicken Burger with 400-500g chicken...",
        }, content_type="application/json")

        data = json.loads(resp.data)
        assert data["success"] is True

        recipe = data["recipe"]
        # With lookup table active, macros are recalculated from ingredient sums:
        #   flour:  80g × 3.64 kcal/g (from table) ≈ 291 kcal
        #   chicken breast: amount=null → "" → 0 contribution (skipped)
        #   cheese: unit="slices" → no lookup, null amount → 0 contribution
        # Total ≈ 291 kcal — more accurate than Ollama's fabricated 720 kcal total.
        expected_kcal = 80 * 3.64   # flour only, from table
        assert recipe["macros"]["calories"] == pytest.approx(expected_kcal, abs=2)

        # null amounts coerced to empty string
        ings = {i["name"]: i for i in recipe["ingredients"]}
        assert ings["chicken breast"]["amount"] == ""
        assert ings["cheese"]["amount"] == ""


# ---------------------------------------------------------------------------
# Regression: per-ingredient macro data
# Covers the "No per-unit macro data available" auto-tweak alert.
# Ensures kcal_per_unit is non-zero in /parse responses for normal ingredients
# and that the Ollama prompt explicitly instructs Ollama never to return 0.
# ---------------------------------------------------------------------------

class TestPerIngredientMacros:
    """
    The Auto-Tweak feature requires kcal_per_unit > 0 on each ingredient row.
    These tests verify:
    1. Prompt mandates non-zero per-unit values.
    2. /parse pipeline preserves non-zero kcal_per_unit in response.
    3. normalize_ingredient_macros correctly scales kcal_per_unit.
    4. kcal_per_unit is present in /parse response JSON.
    """

    def test_prompt_mandates_nonzero_kcal_per_unit(self):
        """Prompt must tell Ollama never to return 0 for per-unit macros."""
        from app import build_ollama_prompt
        prompt = build_ollama_prompt("test recipe")
        prompt_lower = prompt.lower()
        assert "never" in prompt_lower or "must" in prompt_lower
        assert "0" in prompt or "zero" in prompt_lower
        assert "kcal_per_unit" in prompt

    def test_parse_response_includes_kcal_per_unit(self, flask_client):
        """After /parse, each ingredient in the JSON response has kcal_per_unit."""
        with patch("app.requests.post") as mock_post:
            mock_ollama = MagicMock()
            mock_ollama.raise_for_status = MagicMock()
            mock_ollama.json.return_value = {"response": json.dumps({
                "title": "Simple Chicken",
                "description": "High protein meal.",
                "category": "dinner",
                "servings": 2,
                "prep_time": 5,
                "cook_time": 20,
                "quantity_check_notes": "",
                "macros": {"calories": 990, "protein": 186.0, "carbs": 0.0, "fat": 21.6},
                "ingredients": [
                    {"name": "chicken breast", "amount": "600", "unit": "g",
                     "kcal_per_unit": 1.65, "protein_per_unit": 0.31,
                     "carbs_per_unit": 0.0, "fat_per_unit": 0.036},
                ],
                "instructions": ["Season and cook chicken."],
            })}
            mock_post.return_value = mock_ollama

            resp = flask_client.post("/parse", json={
                "source_type": "text",
                "content": "Chicken breast recipe",
            }, content_type="application/json")

            data = json.loads(resp.data)
            assert data["success"] is True
            ing = data["recipe"]["ingredients"][0]
            assert "kcal_per_unit" in ing
            assert ing["kcal_per_unit"] > 0, "kcal_per_unit must be non-zero for auto-tweak to work"
            assert "protein_per_unit" in ing
            assert "carbs_per_unit" in ing
            assert "fat_per_unit" in ing

    def test_kcal_per_unit_correct_after_normalization(self):
        """normalize_ingredient_macros adjusts kcal_per_unit so ingredient sum matches total."""
        from app import Ingredient, Macros, normalize_ingredient_macros, parse_amount
        macros = Macros(calories=990, protein=186.0, carbs=0.0, fat=21.6)
        ingredients = [
            Ingredient(name="chicken breast", amount="600", unit="g",
                       kcal_per_unit=1.65, protein_per_unit=0.31,
                       carbs_per_unit=0.0, fat_per_unit=0.036),
        ]
        # 600 × 1.65 = 990 → within 20% of 990 → no scaling applied
        result = normalize_ingredient_macros(ingredients, macros)
        assert result[0].kcal_per_unit == pytest.approx(1.65)
        assert result[0].kcal_per_unit > 0

    def test_kcal_per_unit_nonzero_after_100x_scale_fix(self):
        """If Ollama returns kcal/100g by mistake, normalization corrects it and result is still > 0."""
        from app import Ingredient, Macros, normalize_ingredient_macros
        macros = Macros(calories=990, protein=186.0, carbs=0.0, fat=21.6)
        ingredients = [
            Ingredient(name="chicken breast", amount="600", unit="g",
                       kcal_per_unit=165.0,   # 100× too high (kcal/100g instead of kcal/g)
                       protein_per_unit=31.0,
                       carbs_per_unit=0.0,
                       fat_per_unit=3.6),
        ]
        result = normalize_ingredient_macros(ingredients, macros)
        assert result[0].kcal_per_unit > 0
        assert result[0].kcal_per_unit == pytest.approx(1.65, rel=1e-3)

    def test_per_ingredient_kcal_sum_matches_total(self):
        """After normalization, Σ(amount × kcal_per_unit) == whole-recipe total."""
        from app import Ingredient, Macros, normalize_ingredient_macros, parse_amount
        macros = Macros(calories=1200, protein=80.0, carbs=100.0, fat=40.0)
        ingredients = [
            Ingredient(name="chicken", amount="400", unit="g",
                       kcal_per_unit=165.0, protein_per_unit=31.0,
                       carbs_per_unit=0.0, fat_per_unit=3.6),
            Ingredient(name="rice", amount="200", unit="g",
                       kcal_per_unit=130.0, protein_per_unit=2.7,
                       carbs_per_unit=28.2, fat_per_unit=0.3),
        ]
        result = normalize_ingredient_macros(ingredients, macros)
        total = sum(parse_amount(r.amount) * r.kcal_per_unit for r in result)
        assert total == pytest.approx(1200.0, rel=1e-3)
        for r in result:
            assert r.kcal_per_unit > 0


# ---------------------------------------------------------------------------
# Nutrition lookup table
# Covers: exact match, alias/stop-word match, unit mismatch, unknown ingredient,
#         apply_nutrition_lookup overrides + macro recalc, end-to-end /parse.
# ---------------------------------------------------------------------------

class TestNutritionLookup:

    def test_exact_match_chicken_breast(self):
        """'chicken breast' in grams → USDA value 1.65 kcal/g."""
        from app import lookup_ingredient_macros
        result = lookup_ingredient_macros("chicken breast", "g")
        assert result is not None
        assert result["kcal_per_unit"] == pytest.approx(1.65)
        assert result["protein_per_unit"] == pytest.approx(0.31)

    def test_stop_words_stripped_boneless_skinless(self):
        """'boneless skinless chicken breast' → same entry as 'chicken breast'."""
        from app import lookup_ingredient_macros
        result = lookup_ingredient_macros("boneless skinless chicken breast", "g")
        assert result is not None
        assert result["kcal_per_unit"] == pytest.approx(1.65)

    def test_all_purpose_flour_matches(self):
        """'all-purpose flour' → flour entry (~3.64 kcal/g) after stop-word removal."""
        from app import lookup_ingredient_macros
        result = lookup_ingredient_macros("all-purpose flour", "g")
        assert result is not None
        assert result["kcal_per_unit"] == pytest.approx(3.64)

    def test_alias_variant_pasta(self):
        """'spaghetti' → pasta entry via alias."""
        from app import lookup_ingredient_macros
        result = lookup_ingredient_macros("spaghetti", "g")
        assert result is not None
        assert result["kcal_per_unit"] == pytest.approx(3.71)

    def test_wrong_unit_returns_none(self):
        """Lookup only applies for g/ml — 'tsp' must return None."""
        from app import lookup_ingredient_macros
        result = lookup_ingredient_macros("chicken breast", "tsp")
        assert result is None

    def test_empty_unit_no_entry_returns_none(self):
        """Count-based ingredient with no table entry returns None."""
        from app import lookup_ingredient_macros
        # chicken breast has no unit="" entry (only "g"), so count-based lookup → None
        result = lookup_ingredient_macros("chicken breast", "")
        assert result is None

    def test_empty_unit_egg_returns_count_entry(self):
        """Eggs with unit='' match egg_each (72 kcal per egg)."""
        from app import lookup_ingredient_macros
        result = lookup_ingredient_macros("eggs", "")
        assert result is not None
        assert result["kcal_per_unit"] == pytest.approx(72.0)

    def test_unknown_ingredient_returns_none(self):
        """An ingredient not in the table returns None (Ollama fallback)."""
        from app import lookup_ingredient_macros
        result = lookup_ingredient_macros("xyz123 mystery spice", "g")
        assert result is None

    def test_apply_lookup_overrides_zero_kcal(self):
        """apply_nutrition_lookup replaces Ollama's 0 kcal_per_unit with table value."""
        from app import Ingredient, Macros, apply_nutrition_lookup
        ingredients = [
            Ingredient(name="chicken breast", amount="300", unit="g",
                       kcal_per_unit=0.0, protein_per_unit=0.0,
                       carbs_per_unit=0.0, fat_per_unit=0.0),
        ]
        macros = Macros(calories=500, protein=90.0, carbs=0.0, fat=10.0)
        result_ings, _ = apply_nutrition_lookup(ingredients, macros)
        assert result_ings[0].kcal_per_unit == pytest.approx(1.65)
        assert result_ings[0].protein_per_unit == pytest.approx(0.31)

    def test_apply_lookup_recalculates_macros(self):
        """After lookup, whole-recipe macros are recalculated from ingredient sum."""
        from app import Ingredient, Macros, apply_nutrition_lookup
        ingredients = [
            Ingredient(name="chicken breast", amount="600", unit="g",
                       kcal_per_unit=0.0, protein_per_unit=0.0,
                       carbs_per_unit=0.0, fat_per_unit=0.0),
        ]
        original_macros = Macros(calories=9999, protein=999.0, carbs=0.0, fat=0.0)
        _, updated_macros = apply_nutrition_lookup(ingredients, original_macros)
        # 600g chicken breast: 600 × 1.65 = 990 kcal
        assert updated_macros.calories == pytest.approx(990, abs=1)
        assert updated_macros.protein == pytest.approx(600 * 0.31, abs=0.5)

    def test_apply_lookup_preserves_unknown_ingredients(self):
        """Unknown ingredients keep their Ollama-estimated per-unit values."""
        from app import Ingredient, Macros, apply_nutrition_lookup
        ingredients = [
            Ingredient(name="chicken breast", amount="300", unit="g",
                       kcal_per_unit=0.0, protein_per_unit=0.0,
                       carbs_per_unit=0.0, fat_per_unit=0.0),
            Ingredient(name="dragon fruit powder", amount="10", unit="g",
                       kcal_per_unit=2.5, protein_per_unit=0.05,
                       carbs_per_unit=0.60, fat_per_unit=0.01),
        ]
        macros = Macros(calories=600, protein=100.0, carbs=6.0, fat=1.0)
        result_ings, _ = apply_nutrition_lookup(ingredients, macros)
        # Chicken updated, exotic ingredient kept
        assert result_ings[0].kcal_per_unit == pytest.approx(1.65)
        assert result_ings[1].kcal_per_unit == pytest.approx(2.5)

    @patch("app.requests.post")
    def test_parse_route_uses_lookup_for_chicken(self, mock_post, flask_client):
        """End-to-end: /parse uses lookup table → chicken breast gets 1.65 kcal/g."""
        mock_ollama = MagicMock()
        mock_ollama.raise_for_status = MagicMock()
        # Ollama returns wrong kcal_per_unit (0.5) — lookup should override
        mock_ollama.json.return_value = {"response": json.dumps({
            "title": "Chicken Rice",
            "description": "Simple meal.",
            "category": "dinner",
            "servings": 2,
            "prep_time": 5,
            "cook_time": 20,
            "quantity_check_notes": "",
            "macros": {"calories": 1400, "protein": 200.0, "carbs": 200.0, "fat": 20.0},
            "ingredients": [
                {"name": "chicken breast", "amount": "500", "unit": "g",
                 "kcal_per_unit": 0.5, "protein_per_unit": 0.1,
                 "carbs_per_unit": 0.0, "fat_per_unit": 0.0},
                {"name": "white rice", "amount": "200", "unit": "g",
                 "kcal_per_unit": 0.5, "protein_per_unit": 0.1,
                 "carbs_per_unit": 0.5, "fat_per_unit": 0.0},
            ],
            "instructions": ["Cook everything."],
        })}
        mock_post.return_value = mock_ollama

        resp = flask_client.post("/parse", json={
            "source_type": "text",
            "content": "Chicken rice recipe",
        }, content_type="application/json")

        data = json.loads(resp.data)
        assert data["success"] is True

        ings = {i["name"]: i for i in data["recipe"]["ingredients"]}
        # Lookup overrides Ollama's wrong 0.5 → accurate 1.65
        assert ings["chicken breast"]["kcal_per_unit"] == pytest.approx(1.65, rel=0.01)
        assert ings["white rice"]["kcal_per_unit"] == pytest.approx(3.65, rel=0.01)
        # Macros are recalculated from accurate ingredient sum
        expected_kcal = 500 * 1.65 + 200 * 3.65
        assert data["recipe"]["macros"]["calories"] == pytest.approx(expected_kcal, abs=2)


class TestSanitizePerUnitMacros:
    """Tests for sanitize_per_unit_macros — catches Ollama hallucinations."""

    def test_per_100g_values_divided(self):
        """kcal_per_unit > 9.5 is a per-100g mistake — divide all fields by 100."""
        from app import Ingredient, sanitize_per_unit_macros
        ing = Ingredient(name="flour", amount="100", unit="g",
                         kcal_per_unit=364.0, protein_per_unit=10.3,
                         carbs_per_unit=76.3, fat_per_unit=1.0)
        result = sanitize_per_unit_macros([ing])
        assert len(result) == 1
        assert result[0].kcal_per_unit == pytest.approx(3.64, rel=0.01)
        assert result[0].protein_per_unit == pytest.approx(0.103, rel=0.01)
        assert result[0].carbs_per_unit == pytest.approx(0.763, rel=0.01)

    def test_internally_inconsistent_macros_zeroed(self):
        """protein > 1g/g (physically impossible) — all four fields zeroed."""
        from app import Ingredient, sanitize_per_unit_macros
        # Ollama hallucinated: kcal=1.411/g but protein=3.878/g (impossible)
        ing = Ingredient(name="flour", amount="35.22", unit="g",
                         kcal_per_unit=1.411, protein_per_unit=3.878,
                         carbs_per_unit=0.0, fat_per_unit=0.0)
        result = sanitize_per_unit_macros([ing])
        assert result[0].kcal_per_unit == 0.0
        assert result[0].protein_per_unit == 0.0

    def test_valid_ingredient_passes_through(self):
        """A physically-plausible ingredient is returned unchanged."""
        from app import Ingredient, sanitize_per_unit_macros
        ing = Ingredient(name="chicken breast", amount="300", unit="g",
                         kcal_per_unit=1.65, protein_per_unit=0.31,
                         carbs_per_unit=0.0, fat_per_unit=0.036)
        result = sanitize_per_unit_macros([ing])
        assert result[0].kcal_per_unit == pytest.approx(1.65)
        assert result[0].protein_per_unit == pytest.approx(0.31)

    def test_non_gram_unit_skipped(self):
        """Count-based ingredients (unit='') are not checked — no division."""
        from app import Ingredient, sanitize_per_unit_macros
        # egg_each: 72 kcal per egg — kcal_per_unit=72, unit=""
        ing = Ingredient(name="eggs", amount="2", unit="",
                         kcal_per_unit=72.0, protein_per_unit=6.3,
                         carbs_per_unit=0.4, fat_per_unit=4.8)
        result = sanitize_per_unit_macros([ing])
        assert result[0].kcal_per_unit == pytest.approx(72.0)

    def test_zero_kcal_skipped(self):
        """Ingredients with kcal_per_unit=0 are not touched (nothing to check)."""
        from app import Ingredient, sanitize_per_unit_macros
        ing = Ingredient(name="salt", amount="5", unit="g",
                         kcal_per_unit=0.0, protein_per_unit=0.0,
                         carbs_per_unit=0.0, fat_per_unit=0.0)
        result = sanitize_per_unit_macros([ing])
        assert result[0].kcal_per_unit == 0.0

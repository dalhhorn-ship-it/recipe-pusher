# RecipePusher — Product Requirements Document

**Product:** RecipePusher
**Author:** Trufolati
**Stack:** Flask · Ollama (gemma3:4b) · Pydantic v2 · Tailwind CSS (dark mode) · Supabase Edge Functions
**Status:** Active development

---

## 1. Overview

RecipePusher is a local web tool that takes a recipe — as raw text or a URL — and turns it into a structured, macro-accurate recipe card ready to push to a Supabase backend. It uses a local Ollama LLM to parse free-form recipe text, corrects the AI's nutritional guesses with a USDA-sourced lookup table, and lets the user tweak ingredient amounts until per-serving macros hit a configurable calorie/protein target.

---

## 2. Problem Statement

Manually entering recipes into a nutrition-tracking app is slow and error-prone. LLMs can extract recipe structure reliably but produce inconsistent macro estimates (±30–40% error). Public nutrition APIs (e.g. Open Food Facts) cover branded products, not generic cooking ingredients, and have tight rate limits.

RecipePusher solves all three problems in one local tool:

- **Extraction** — LLM parses any recipe format into structured data
- **Accuracy** — embedded USDA lookup table overrides LLM macro guesses for ~400 common ingredients
- **Control** — per-ingredient macro editing and an auto-tweak algorithm let the user hit a calorie target before saving

---

## 3. User Flow

```
Paste text, URL, or screenshot (⌘V clipboard paste)
       ↓
  Add to Queue (supports multiple items)
       ↓
  Parse All → /parse endpoint (serial, one per queue item)
       ↓
  Ollama (gemma3:4b) → structured recipe JSON
       ↓
  convert_ingredients_to_metric   ← imperial/non-metric → g/ml
       ↓
  sanitize_per_unit_macros        ← zero out physically-impossible LLM values
       ↓
  apply_nutrition_lookup          ← USDA table overrides per-unit macros
       ↓
  normalize_ingredient_macros     ← scale per-unit to match recipe-level totals
       ↓
  compute_serving                 ← derive per-serving macros & target checks
       ↓
  Recipe card rendered in UI (dark mode, fully editable)
       ↓
  User adjusts amounts / edits macros / uses Auto-Tweak
       ↓
  /save → Supabase Edge Function
```

---

## 4. Features

### 4.1 Recipe Parsing

- **Input:** Free-form text, public URL (web scraper strips page boilerplate, requires ≥200 chars of body text), or clipboard screenshot (`screenshot_b64` passed through to response)
- **LLM:** Ollama `gemma3:4b` running locally — no external API calls for parsing
- **Output fields:** title, description, category, servings, prep/cook time, ingredients list, macro totals, per-serving macro data, target-hit booleans, instructions, quantity check notes
- **Retry logic:** up to 3 attempts if Ollama returns malformed JSON
- **Categories:** breakfast · lunch · dinner · snack · dessert · appetizer · side-dish
- **Pydantic coercions:** flat macro keys (`total_calories` etc.) reconstructed into `macros` dict; null string fields coerced to `""`; servings strings (e.g. `"10 tot 12 personen"`) → first integer; time strings (e.g. `"1uur 30minuten"`) → total minutes

### 4.2 Unit Conversion

Converts all imperial/non-metric amounts to metric before nutrition lookup:

| Input unit | Output |
|---|---|
| oz | g (×28.3495) |
| lb / lbs | g (×453.592) |
| cup / cups | g (×240.0) |
| tbsp | ml (×14.787) |
| tsp | ml (×4.929) |
| fl oz / floz | ml (×29.574) |
| pint / pints | ml (×473.176) |
| quart / quarts | ml (×946.353) |
| gr | g (×1.0) |
| kg / kilo / kilogram | g (×1000) |
| l / liter / litre / liter(s) | ml (×1000) |

Macro per-unit values are scaled inversely so total nutrition is preserved.

### 4.3 USDA Nutrition Lookup Table

Embedded `nutrition_data.json` with ~380 ingredients sourced from USDA FoodData Central SR Legacy.

**Coverage (382 entries):**
- **Proteins / Meat:** chicken breast/thigh/wings, ground beef, steak, turkey breast, pork tenderloin/chop/belly, bacon, ham, prosciutto, pancetta, lamb, veal, duck breast, bison, venison, beef ribs/liver, chorizo, salami, pepperoni, Italian sausage, hot dog
- **Fish & Seafood:** salmon, tuna, shrimp, cod, tilapia, halibut, sea bass, mahi-mahi, sardines, anchovies, crab, lobster, scallops, clams, oysters, mackerel, rainbow trout, herring, squid, catfish, snapper, flounder, swordfish
- **Plant Proteins:** firm/silken tofu, tempeh, seitan, nutritional yeast, TVP
- **Dairy:** whole/skim/2%/oat/almond/soy milk, butter, cream cheese, cheddar, mozzarella, parmesan, swiss, gruyere, gouda, provolone, colby jack, brie, blue cheese, feta, goat cheese, American cheese, ricotta, cottage cheese, heavy cream, sour cream, cream fraiche, kefir, greek yogurt, half-and-half, buttermilk, evaporated/condensed milk, whey protein
- **Grains:** all-purpose/whole wheat/rye/rice/almond/semolina flour, white/brown rice (raw + cooked), pasta (dry + cooked), oats, quinoa (dry + cooked), barley, bulgur, farro, millet, couscous, polenta, panko, wheat germ, tapioca starch, tortillas (corn + flour), pita, naan, granola, cornflakes
- **Oils:** olive, vegetable, coconut, sesame, avocado, walnut, flaxseed (ml + g entries); ghee
- **Vegetables:** onion, garlic, tomato, carrot, broccoli, spinach, potato, sweet potato, bell pepper, zucchini, mushroom, lettuce, cucumber, celery, corn, kale, green beans, asparagus, cauliflower, eggplant, cabbage, leek, avocado, artichoke, beet, bok choy, brussels sprouts, butternut squash, chili pepper, collard greens, fennel, green onion, jalapeño, okra, parsnip, peas, radish, shallots, snap peas, swiss chard, turnip, water chestnuts, pumpkin, arugula, red cabbage, tomatillo, yellow squash, spaghetti squash, napa cabbage, endive, rutabaga, cherry tomato, sun-dried tomato, watercress, bamboo shoots, kohlrabi, celery root, edamame, acorn squash
- **Fruits:** banana, apple, mango, strawberry, blueberry, lemon, lime, orange, grapefruit, pineapple, grapes, watermelon, cantaloupe, peach, pear, cherry, plum, kiwi, pomegranate, raspberry, cranberry, blackberry, papaya, fig, date, raisin, apricot, nectarine, persimmon, passion fruit, guava, lychee
- **Legumes:** black beans, chickpeas, lentils, kidney beans, navy beans, pinto beans, split peas, black-eyed peas, great northern beans, fava beans, mung beans, adzuki beans, lima beans
- **Nuts & Seeds:** almonds, walnuts, peanuts, cashews, sesame seeds, chia seeds, pistachios, pecans, macadamia, hazelnuts, pine nuts, flaxseeds, sunflower seeds, pumpkin seeds, hemp seeds, brazil nuts, coconut flakes; almond butter, peanut butter, tahini
- **Sweeteners/Baking:** white/brown/powdered sugar, honey, maple syrup, agave, molasses, corn syrup, vanilla extract, baking powder, baking soda, yeast, stevia, erythritol, dark chocolate, cocoa powder
- **Condiments:** mayo, ketchup, mustard, dijon mustard, tomato paste/sauce, soy sauce, worcestershire, hot sauce, sriracha, fish sauce, oyster sauce, hoisin, teriyaki, BBQ sauce, ranch, caesar, balsamic/apple cider/red wine vinegar, miso paste, salsa, pesto, guacamole, sweet chili sauce, red curry paste, tzatziki, hummus, lemon juice, coconut milk
- **Herbs & Spices:** basil, oregano, thyme, rosemary, parsley, cilantro, dill, mint, chives, sage, turmeric, cumin, coriander, paprika, smoked paprika, cayenne, chili powder, garlic/onion powder, ginger (fresh + ground), cinnamon, nutmeg, allspice, cloves, cardamom, black/white pepper, red pepper flakes, curry powder, garam masala, Italian seasoning, fennel seed, bay leaves, lemongrass, star anise, mustard seed, za'atar, five spice
- **Beverages:** coffee, green tea, orange/apple juice, red/white wine, beer, chicken/beef/vegetable broth, coconut water, sparkling water, stock
- **Count-based (unit=""):** egg, egg white, egg yolk, avocado, onion, garlic clove/head, tomato, cherry tomato, cheese slice, burger bun, lemon, lime, banana, apple, orange, strawberry, bread slice, tortilla, pita, potato, sweet potato, carrot, jalapeño

**Matching algorithm (F1 token scoring):**
1. Only fires for unit `g`, `ml`, or `""` (count-based)
2. Tokenize ingredient name: lowercase, remove stop-words (fresh/raw/cooked/diced/etc.), filter tokens <3 chars
3. For each alias in the table compute F1 = 2·precision·recall / (precision+recall)
4. Return best match if F1 ≥ 0.5, else fall back to Ollama's estimate

### 4.4 Macro Sanity Check

`sanitize_per_unit_macros` runs before the lookup and detects two classes of Ollama hallucination:

| Condition | Action |
|---|---|
| `kcal_per_unit > 9.5` (per-100g mistake) | Divide all four macro fields by 100 |
| `prot×4 + carb×4 + fat×9 > kcal×3` (internally inconsistent) | Zero all four fields — lookup/normalisation takes over |

Only applies to `g` and `ml` unit ingredients with `kcal_per_unit > 0`.

### 4.5 Recipe Card UI

Dark-mode single-page app (Tailwind CSS, zinc-950 background). Includes a light/dark toggle button in the header. Each parsed recipe renders as a card with:

- **Header:** title (inline editable), description (editable textarea), category dropdown, servings, prep/cook time — all editable
- **Macro target bar:** two-row layout — Auto-Tweak / Reset buttons on row 1; live kcal · protein · fat per serving (with green/amber target dots) on row 2 directly below
- **Per-ingredient rows:**
  - `[−]` / `[+]` buttons step amount by 5% (multiplicative; additive fallback when amount is 0)
  - Amount (editable number), unit (editable text), ingredient name (editable text with USDA autocomplete)
  - Always-visible `[✕]` button to remove an ingredient row
  - Macro totals row: editable kcal · g prot · g carb · g fat (amount × per_unit, live-updated; editing back-calculates per_unit)
  - **per g** toggle button: reveals per-gram input row for manual USDA override
- **+ Add ingredient** button appends a new blank row
- **Instructions:** editable textarea per step, hover `[✕]` to remove, **+ Add step** button
- **Save to Database** button

### 4.11 Recipe Language Translation & Ingredient Normalization

The Ollama parsing prompt enforces two rules regardless of the source recipe language:

- **English-only output:** All fields (title, description, instructions, ingredient names) are output in English, even if the source recipe is in Dutch, French, German, etc.
- **USDA name normalization:** Ingredient names are normalized to their standard English USDA equivalents (e.g. `"biologisch runder gehakt"` → `"ground beef"`, `"kipfilet"` → `"chicken breast"`, `"roomboter"` → `"butter"`). This maximizes autocomplete accuracy and USDA lookup hit rate.

### 4.10 Ingredient Autocomplete

When typing in any ingredient name field, a dropdown appears with up to 8 matching entries from the embedded USDA nutrition table:

- Triggers after ≥ 2 characters; filters by substring match across all aliases
- Each suggestion shows: canonical ingredient name · kcal/unit · protein · fat
- Selecting a suggestion auto-fills: name, unit, and all four per-unit macro fields (`kcal_per_unit`, `protein_per_unit`, `carbs_per_unit`, `fat_per_unit`)
- Macro totals and the per-serving bar update immediately
- Powered by `GET /nutrition` endpoint (returns all USDA entries as JSON)
- Works for both parsed ingredient rows and manually added rows

### 4.6 Queue & Batch Parsing

The input section operates as a queue before parsing begins:

- **Add to Queue** button appends the current URL/text input (and any attached screenshot) as a queue item
- The queue is displayed as a list below the input; individual items can be removed with `[✕]`
- **Clear** button empties the queue
- **Parse All** button sends all queued items to `/parse` serially and renders a recipe card for each
- The Parse All button is disabled when the queue is empty

### 4.7 Screenshot Capture

- Paste a screenshot from the clipboard with ⌘V / Ctrl+V while the input area is focused
- A preview thumbnail appears inline with a **Remove** button
- The screenshot is base64-encoded and sent as `screenshot_b64` in the `/parse` request
- The backend passes it through as `image_base64` in the response, and includes it in the `/save` payload to Supabase

### 4.8 Macro Targets Panel

Collapsible panel (toggle chevron, state not persisted — targets persisted to `localStorage`) with four configurable targets:

| Setting | Default |
|---|---|
| Target kcal / serving | 575 |
| Kcal tolerance % | 10 |
| Target protein g / serving | 43 |
| Protein tolerance % | 15 |

### 4.9 Auto-Tweak

Proportionally scales all ingredient amounts until per-serving kcal lands within the tolerance band around the target. Respects protein floor. Triggered manually per recipe card. Reset button restores original parsed amounts.

### 4.8 Live Macro Recalculation

Editing any ingredient amount or macro total immediately recalculates:
- Each ingredient's macro total inputs (amount × per_unit)
- The recipe's kcal/serving display in the target bar
- The hidden macro total inputs used by Save

### 4.9 Save to Supabase

`POST /save` sends the recipe JSON to a Supabase Edge Function URL (configured via `RECIPE_INGEST_API_KEY` + `SUPABASE_EDGE_FUNCTION_URL` env vars). The UI shows success/error feedback inline on the card.

---

## 5. API Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Serve the single-page UI |
| `GET` | `/nutrition` | Return USDA nutrition entries as JSON for autocomplete |
| `POST` | `/parse` | Parse recipe text or URL, return structured recipe JSON |
| `POST` | `/save` | Forward recipe JSON to Supabase Edge Function |

### POST /parse

**Request:**
```json
{
  "source_type": "text" | "url",
  "content": "<raw text or URL>"
}
```

**Response:**
```json
{
  "success": true,
  "recipe": {
    "title": "...",
    "description": "...",
    "category": "dinner",
    "servings": 4,
    "prep_time": 10,
    "cook_time": 30,
    "macros": { "calories": 520, "protein": 42.0, "carbs": 35.0, "fat": 18.0 },
    "ingredients": [
      {
        "name": "chicken breast",
        "amount": "500",
        "unit": "g",
        "kcal_per_unit": 1.65,
        "protein_per_unit": 0.31,
        "carbs_per_unit": 0.0,
        "fat_per_unit": 0.036
      }
    ],
    "instructions": ["..."],
    "quantity_check_notes": ""
  }
}
```

---

## 6. Data Model

### Ingredient
| Field | Type | Description |
|---|---|---|
| `name` | str | Ingredient name |
| `amount` | str | Numeric amount as string (supports fractions) |
| `unit` | str | `g`, `ml`, `""` (count), or other unit |
| `kcal_per_unit` | float | kcal per 1 unit |
| `protein_per_unit` | float | grams protein per 1 unit |
| `carbs_per_unit` | float | grams carbs per 1 unit |
| `fat_per_unit` | float | grams fat per 1 unit |

### Macros
| Field | Type | Description |
|---|---|---|
| `calories` | int | Total recipe kcal |
| `protein` | float | Total recipe protein (g) |
| `carbs` | float | Total recipe carbs (g) |
| `fat` | float | Total recipe fat (g) |

---

## 7. Configuration

| Env var | Purpose |
|---|---|
| `SUPABASE_EDGE_FUNCTION_URL` | Endpoint to push saved recipes to |
| `RECIPE_INGEST_API_KEY` | Bearer token for Supabase Edge Function |

App-level constants in `app.py`:
- `OLLAMA_MODEL` — `gemma3:4b`
- `OLLAMA_MAX_RETRIES` — `3`
- `DEFAULT_KCAL_TARGET` — `575`
- `DEFAULT_PROTEIN_TARGET` — `43.0`

---

## 8. Tech Stack

| Layer | Technology |
|---|---|
| Backend | Python 3.9 · Flask |
| LLM | Ollama (local) · gemma3:4b |
| Data validation | Pydantic v2 |
| Frontend | Vanilla JS · Tailwind CSS (CDN) |
| Nutrition data | Embedded JSON (USDA FoodData Central) |
| Storage | Supabase (via Edge Function) |
| Tests | pytest (104 tests) |

---

## 9. Out of Scope

- User accounts / authentication
- Recipe history / local database
- Barcode scanning or photo input
- Mobile app
- Automatic macro target optimisation (only proportional scaling)

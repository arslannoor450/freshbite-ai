import json
import os
import re

import httpx

from backend.app.schemas.recipes import Recipe, RecipeRequest

OLLAMA_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://localhost:11434",
)
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:1.7b")

ALLERGEN_GROUPS = {
    "milk": {
        "milk", "dairy", "lactose", "casein", "whey",
        "cheese", "butter", "ghee", "cream", "yogurt",
        "yoghurt", "paneer",
    },
    "egg": {"egg", "eggs", "albumin", "mayonnaise"},
    "peanut": {"peanut", "peanuts", "groundnut", "groundnuts"},
    "tree_nuts": {
        "tree nut", "tree nuts", "almond", "almonds",
        "cashew", "cashews", "walnut", "walnuts",
        "pistachio", "pistachios", "pecan", "pecans",
        "hazelnut", "hazelnuts", "macadamia",
        "brazil nut", "brazil nuts",
    },
    "wheat_gluten": {
        "wheat", "gluten", "barley", "rye", "semolina",
        "couscous", "bulgur", "seitan", "malt",
    },
    "soy": {"soy", "soya", "soybean", "soybeans", "tofu", "tempeh"},
    "fish": {"fish", "anchovy", "anchovies", "tuna", "salmon"},
    "shellfish": {
        "shellfish", "shrimp", "prawn", "prawns",
        "crab", "lobster", "crayfish", "oyster", "mussels",
    },
    "sesame": {"sesame", "tahini", "sesame oil"},
}

ALLERGY_LOOKUP = {
    alias: group
    for group, aliases in ALLERGEN_GROUPS.items()
    for alias in aliases
}


class RecipeModelUnavailable(Exception):
    pass


class RecipeGenerationError(Exception):
    pass


class UnsupportedAllergyError(Exception):
    pass


class AllergenViolation(Exception):
    def __init__(self, allergens):
        self.allergens = allergens
        super().__init__("Generated recipe contains a declared allergen.")


def normalize_allergies(allergies: list[str]) -> list[str]:
    groups = []

    for allergy in allergies:
        normalized = allergy.strip().lower().replace("-", "_")
        canonical = normalized.replace(" ", "_")

        if canonical in ALLERGEN_GROUPS:
            group = canonical
        else:
            group = (
                ALLERGY_LOOKUP.get(normalized.replace("_", " "))
                or ALLERGY_LOOKUP.get(normalized)
            )

        if group is None:
            raise UnsupportedAllergyError(normalized)

        if group not in groups:
            groups.append(group)

    return groups


def find_matching_recipe_allergens(recipe, groups: list[str]) -> dict[str, list[str]]:
    matches = {}
    source_lines = [*recipe.ingredients, *recipe.preparation_steps]

    for group in groups:
        aliases = ALLERGEN_GROUPS[group]
        pattern = r"(?<![a-z])(?:"
        pattern += "|".join(
            re.escape(alias)
            for alias in sorted(aliases, key=len, reverse=True)
        )
        pattern += r")(?![a-z])"

        group_matches = []

        for line in source_lines:
            searchable = line.lower()

            if group == "milk":
                searchable = re.sub(
                    r"\b(?:[a-z-]+\s+){0,2}"
                    r"(?:coconut|soy|soya|oat|almond|cashew)\s+"
                    r"(?:yogurt|yoghurt)\b",
                    "",
                    searchable,
                )

            if re.search(pattern, searchable, flags=re.IGNORECASE):
                group_matches.append(line)

        if group_matches:
            matches[group] = group_matches

    return matches


def validate_recipe_allergens(recipe: Recipe, allergies: list[str]) -> None:
    selected_groups = normalize_allergies(allergies)
    ingredients_text = " ".join(recipe.ingredients).lower()
    steps_text = " ".join(recipe.preparation_steps).lower()
    violations = []

    plant_yogurt = re.search(
        r"\b(?:[a-z-]+\s+){0,2}"
        r"(?:coconut|soy|soya|oat|almond|cashew)\s+"
        r"(?:yogurt|yoghurt)\b",
        ingredients_text,
    )

    if plant_yogurt:
        steps_text = re.sub(
            r"\bdairy\s+(?:yogurt|yoghurt)\b",
            "",
            steps_text,
        )

    recipe_name = (
        getattr(recipe, "recipe_name", None)
        or getattr(recipe, "name", "")
    )

    searchable_text = (
        f"{recipe_name.lower()} {ingredients_text} {steps_text}"
    )

    for group in selected_groups:
        group_text = searchable_text

        if group == "milk":
            group_text = re.sub(
                r"\b(?:[a-z-]+\s+){0,2}"
                r"(?:(?:coconut|soy|soya|oat|almond|cashew)\s+"
                r"(?:milk|yogurt|yoghurt|cream)|rice\s+milk)\b",
                "plant-based substitute",
                group_text,
            )

        aliases = ALLERGEN_GROUPS[group]
        pattern = r"(?<![a-z])(?:"
        pattern += "|".join(
            re.escape(alias)
            for alias in sorted(aliases, key=len, reverse=True)
        )
        pattern += r")(?![a-z])"

        if re.search(pattern, group_text, flags=re.IGNORECASE):
            violations.append(group)

    if violations:
        raise AllergenViolation(violations)


def _ask_ollama_json(system_message: str, prompt: dict, num_predict: int = 768):
    try:
        response = httpx.post(
            f"{OLLAMA_URL.rstrip('/')}/api/chat",
            json={
                "model": OLLAMA_MODEL,
                "think": False,
                "messages": [
                    {"role": "system", "content": system_message},
                    {"role": "user", "content": json.dumps(prompt)},
                ],
                "format": "json",
                "stream": False,
                "options": {
                    "temperature": 0.1,
                    "num_predict": num_predict,
                },
            },
            timeout=180.0,
        )
        response.raise_for_status()
    except (httpx.TimeoutException, httpx.ConnectError, httpx.RequestError):
        raise RecipeModelUnavailable from None
    except httpx.HTTPStatusError:
        raise RecipeModelUnavailable from None

    try:
        return json.loads(response.json()["message"]["content"])
    except (KeyError, TypeError, ValueError):
        raise RecipeGenerationError(
            "The model returned invalid JSON."
        ) from None



def generate_freshness_explanation(
    condition: str,
    confidence: float,
    class_probabilities: dict[str, float],
) -> str | None:
    confidence_percent = round(confidence * 100)

    if condition == "stale":
        return (
            "The model classified this item as stale because its image "
            "pattern most closely matches stale examples in its training "
            f"data. Its confidence score is {confidence_percent}%, but this "
            "is a model prediction, not confirmation that the food is spoiled."
        )

    if condition == "fresh":
        return (
            "The model classified this item as fresh because its image "
            "pattern most closely matches fresh examples in its training "
            f"data. Its confidence score is {confidence_percent}%, but this "
            "does not guarantee that the food is safe to eat."
        )

    return None


def generate_recipe_from_name(recipe_name: str) -> Recipe:
    prompt = {
        "recipe_name": recipe_name.strip(),
        "requirements": [
            "Generate a complete, practical recipe for the named dish.",
            "Use the dish's commonly recognized cuisine and cooking style.",
            "Provide ingredient quantities and preparation instructions.",
            "List every ingredient used in the preparation steps.",
            "Do not add unrelated ingredients or change the dish identity.",
            "Return a plausible recipe, not a claim of an exact original formula.",
        ],
    }

    result = _ask_ollama_json(
        (
            "You are a recipe generation assistant. Generate a practical recipe "
            "for the requested dish. Include quantities in every ingredient "
            "where practical. Return only JSON with exactly these keys: "
            "recipeName, ingredients, preparationSteps. Ingredients and steps "
            "must be arrays of strings. Do not include markdown."
        ),
        prompt,
        num_predict=1024,
    )

    try:
        return Recipe.model_validate(result)
    except (TypeError, ValueError):
        raise RecipeGenerationError(
            "The model returned an invalid recipe."
        ) from None


def infer_ingredient_allergens(selected_ingredients: list[str]) -> list[str]:
    supported = sorted(ALLERGEN_GROUPS)

    result = _ask_ollama_json(
        (
            "You classify food ingredients for allergen screening. Examine "
            "each selected ingredient and identify only allergens clearly "
            "present or commonly inherent in that ingredient. Supported "
            "canonical groups are: " + ", ".join(supported) + ". "
            "Do not guess hidden ingredients in an unspecified packaged "
            "product. If an ingredient is ambiguous, mark it uncertain. "
            "Return only JSON with keys allergens and uncertain. allergens "
            "must be an array of canonical group strings. uncertain must be "
            "a boolean. Do not include markdown."
        ),
        {"selected_ingredients": selected_ingredients},
        num_predict=256,
    )

    try:
        groups = result["allergens"]
        uncertain = result["uncertain"]

        if not isinstance(groups, list) or not isinstance(uncertain, bool):
            raise TypeError

        if any(group not in ALLERGEN_GROUPS for group in groups):
            raise ValueError

        if uncertain:
            raise ValueError(
                "The allergen identity of one or more selected ingredients "
                "is uncertain. Check the ingredient label before adapting it."
            )

        return list(dict.fromkeys(groups))
    except (KeyError, TypeError, ValueError) as error:
        if str(error).startswith("The allergen identity"):
            raise
        raise RecipeGenerationError(
            "The model could not classify the selected ingredients reliably."
        ) from None

def generate_recipe(request: RecipeRequest) -> Recipe:
    prompt = {
        "available_ingredients": request.ingredients,
        "allergies_to_avoid": request.allergies,
        "dietary_preferences": request.dietary_preferences,
        "cuisine": request.cuisine,
        "maximum_preparation_minutes": request.max_prep_time,
    }

    system_message = (
        "You are a recipe generation assistant. Generate one practical recipe "
        "using the user's available ingredients. Respect all listed allergies "
        "and dietary preferences. Never include an allergen or suggest it as "
        "an optional ingredient. Do not invent ingredients that violate the "
        "user's restrictions. Include every ingredient used in the steps in "
        "the ingredients list. Return only valid JSON with exactly these keys: "
        "recipeName, ingredients, preparationSteps. Each ingredient and step "
        "must be a string. Do not include markdown."
    )

    try:
        response = httpx.post(
            f"{OLLAMA_URL.rstrip('/')}/api/chat",
            json={
                "model": OLLAMA_MODEL,
                "messages": [
                    {"role": "system", "content": system_message},
                    {
                        "role": "user",
                        "content": json.dumps(prompt),
                    },
                ],
                "format": "json",
                "stream": False,
                "options": {"temperature": 0.2},
            },
            timeout=180.0,
        )
        response.raise_for_status()

    except (httpx.TimeoutException, httpx.ConnectError, httpx.RequestError):
        raise RecipeModelUnavailable from None
    except httpx.HTTPStatusError:
        raise RecipeModelUnavailable from None

    try:
        content = response.json()["message"]["content"]
        recipe = Recipe.model_validate(json.loads(content))
    except (KeyError, TypeError, ValueError):
        raise RecipeGenerationError from None

    return recipe


def adapt_existing_recipe(original_recipe, allergies: list[str]):
    from backend.app.schemas.recipes import (
        Recipe,
        RecipeSubstitution,
    )

    selected_groups = normalize_allergies(allergies)
    matching_allergens = find_matching_recipe_allergens(
        original_recipe,
        selected_groups,
    )

    if not matching_allergens:
        return (
            Recipe(
                recipe_name=original_recipe.name,
                ingredients=original_recipe.ingredients,
                preparation_steps=original_recipe.preparation_steps,
            ),
            [],
        )

    prompt = {
        "original_recipe": original_recipe.model_dump(),
        "allergens_to_remove": selected_groups,
        "ingredients_and_steps_requiring_review": matching_allergens,
        "requirements": [
            "Preserve the original recipe name and dish identity.",
            "Preserve its cuisine, characteristic flavour profile and cooking method.",
            "Keep every original ingredient that does not need to change.",
            "Replace only ingredients that contain or commonly derive from a selected allergen.",
            "Do not add a selected allergen as an optional ingredient or garnish.",
            "Use practical, commonly available substitutes.",
            "Adjust quantities and preparation steps only where the substitutions require it.",
            "List every substitution and briefly explain why it is suitable.",
            "Include every ingredient used in the preparation steps in the ingredient list.",
            "Do not claim that the adapted dish has exactly the same taste or texture.",
        ],
    }

    system_message = (
        "You adapt existing recipes for declared food-allergen avoidance. "
        "Do not invent a different dish. Preserve the original recipe's identity, "
        "cuisine, flavour direction and cooking method as closely as possible. "
        "Change only ingredients that need replacing. Choose a specific, practical substitute rather than a vague phrase such as dairy-free substitute. For dairy yogurt, consider unsweetened coconut yogurt when suitable for the user's other restrictions. Check that the replacement does not contain any other selected allergen. Check both ingredients "
        "and preparation instructions for selected allergens. Return only valid "
        "JSON with exactly these keys: adaptedRecipe, substitutions. "
        "adaptedRecipe must contain recipeName, ingredients and preparationSteps. "
        "substitutions must be an array of objects with original_ingredient, "
        "replacement_ingredient and reason. Use strings for all values. "
        "Do not include markdown or additional keys."
    )

    try:
        response = httpx.post(
            f"{OLLAMA_URL.rstrip('/')}/api/chat",
            json={
                "model": OLLAMA_MODEL,
                "think": False,
                "messages": [
                    {"role": "system", "content": system_message},
                    {"role": "user", "content": json.dumps(prompt)},
                ],
                "format": "json",
                "stream": False,
                "options": {
                    "temperature": 0.1,
                    "num_predict": 512,
                },
            },
            timeout=180.0,
        )
        response.raise_for_status()
    except (httpx.TimeoutException, httpx.ConnectError, httpx.RequestError):
        raise RecipeModelUnavailable from None
    except httpx.HTTPStatusError:
        raise RecipeModelUnavailable from None

    try:
        content = response.json()["message"]["content"]
        result = json.loads(content)
        adapted_recipe = Recipe.model_validate(result["adaptedRecipe"])
        substitutions = [
            RecipeSubstitution.model_validate(item)
            for item in result["substitutions"]
        ]
    except (KeyError, TypeError, ValueError):
        raise RecipeGenerationError from None

    validate_recipe_allergens(adapted_recipe, selected_groups)

    return adapted_recipe, substitutions



def adapt_selected_ingredients(
    original_recipe,
    selected_ingredients: list[str],
    restriction_type: str,
    allergies: list[str] | None = None,
):
    from backend.app.schemas.recipes import RecipeSubstitution

    original_ingredients = original_recipe.ingredients
    selected = []

    for requested in selected_ingredients:
        match = next(
            (
                ingredient
                for ingredient in original_ingredients
                if ingredient.casefold() == requested.casefold()
            ),
            None,
        )
        if match is None:
            raise ValueError("A selected ingredient is not in the original recipe.")
        if match not in selected:
            selected.append(match)

    if not selected:
        raise ValueError("Select at least one original ingredient.")

    prompt = {
        "original_recipe": original_recipe.model_dump(),
        "ingredients_to_replace": selected,
        "reason_for_restriction": restriction_type,
        "allergies_to_avoid": normalize_allergies(allergies or []),
        "requirements": [
            "Recommend one specific replacement for each selected ingredient.",
            "Use practical ingredients commonly available in Pakistani kitchens.",
            "Preserve the original dish identity, cuisine and flavour profile.",
            "Respect the restriction type: allergy, intolerance, preference or unavailable.",
            "Do not treat a preference as an allergy.",
            "For allergies, avoid every declared allergen group.",
            "Do not recommend an ingredient that conflicts with any declared allergy.",
            "Check replacement ingredients and their common allergen sources.",
            "Do not claim guaranteed allergy safety or identical taste.",
            "Return exactly one substitution for each selected ingredient.",
            "Do not return an adapted recipe or a rewritten ingredient list.",
        ],
    }

    system_message = (
        "You are a precise recipe ingredient substitution assistant. "
        "Your only task is to recommend one suitable replacement for each "
        "selected original ingredient. Do not rewrite the recipe. Do not "
        "invent extra ingredients. Preserve the dish identity and cuisine. "
        "Respect the restriction type. Do not treat preferences as allergies. "
        "For allergies, avoid the declared allergen groups. "
        "Return ONLY valid JSON with exactly one key: substitutions. "
        "substitutions must be an array of objects containing "
        "original_ingredient, replacement_ingredient and reason as strings. "
        "Do not use markdown."
    )

    try:
        response = httpx.post(
            f"{OLLAMA_URL.rstrip('/')}/api/chat",
            json={
                "model": OLLAMA_MODEL,
                "think": False,
                "messages": [
                    {"role": "system", "content": system_message},
                    {"role": "user", "content": json.dumps(prompt)},
                ],
                "format": "json",
                "stream": False,
                "options": {
                    "temperature": 0.1,
                    "num_predict": 512,
                },
            },
            timeout=180.0,
        )
        response.raise_for_status()
    except (httpx.TimeoutException, httpx.ConnectError, httpx.RequestError):
        raise RecipeModelUnavailable from None
    except httpx.HTTPStatusError:
        raise RecipeModelUnavailable from None

    try:
        result = json.loads(response.json()["message"]["content"])
        raw_substitutions = result["substitutions"]

        if not isinstance(raw_substitutions, list):
            raise TypeError("Substitutions must be an array.")

        substitutions = [
            RecipeSubstitution.model_validate(item)
            for item in raw_substitutions
        ]
    except (KeyError, TypeError, ValueError):
        raise RecipeGenerationError(
            "The model returned an invalid substitution response."
        ) from None

    returned_originals = [
        item.original_ingredient.casefold()
        for item in substitutions
    ]
    expected_originals = [
        item.casefold()
        for item in selected
    ]

    if (
        len(returned_originals) != len(expected_originals)
        or set(returned_originals) != set(expected_originals)
    ):
        raise RecipeGenerationError

    adapted_recipe = original_recipe.model_copy(deep=True)

    descriptors = {
        "plain", "fresh", "dried", "chopped", "sliced",
        "minced", "grated", "cubed", "beaten", "cooked",
        "cooled", "medium", "small", "large",
    }
    units = {
        "g", "kg", "ml", "l", "cup", "cups", "tbsp", "tsp",
        "clove", "cloves", "stick", "sticks", "pod", "pods",
    }

    quantity_pattern = re.compile(
        r"^\s*((?:\d+/\d+|\d+(?:\.\d+)?)\s*"
        r"(?:(?:g|kg|ml|l|cups?|tbsp|tsp|cloves?|sticks?|pods?)\b\s*)?"
        r"(?:(?:small|medium|large)\s+)?)",
        re.IGNORECASE,
    )

    for substitution in substitutions:
        original = next(
            (
                ingredient
                for ingredient in selected
                if ingredient.casefold()
                == substitution.original_ingredient.casefold()
            ),
            None,
        )

        if original is None:
            raise RecipeGenerationError

        original_name = original.split(",", 1)[0]
        words = [
            word.casefold()
            for word in re.findall(r"[a-zA-Z]+", original_name)
            if word.casefold() not in descriptors
            and word.casefold() not in units
        ]

        replacement_name = substitution.replacement_ingredient.strip()

        if not words or not replacement_name:
            raise RecipeGenerationError

        replacement_quantity = quantity_pattern.match(replacement_name)
        if replacement_quantity:
            replacement_name = replacement_name[
                replacement_quantity.end():
            ].strip()

        if not replacement_name:
            raise RecipeGenerationError

        replacement_name = (
            replacement_name[0].lower() + replacement_name[1:]
        )

        original_quantity = quantity_pattern.match(original)
        quantity_prefix = (
            original_quantity.group(1)
            if original_quantity
            else ""
        )

        original_suffix = original.partition(",")[2].strip()
        suffix = f", {original_suffix}" if original_suffix else ""

        replacement_line = (
            f"{quantity_prefix}{replacement_name}{suffix}"
        )

        ingredient_index = next(
            (
                index
                for index, ingredient in enumerate(adapted_recipe.ingredients)
                if ingredient.casefold() == original.casefold()
            ),
            None,
        )

        if ingredient_index is None:
            raise RecipeGenerationError

        adapted_recipe.ingredients[ingredient_index] = replacement_line

        ingredient_name = " ".join(words)
        pattern = re.compile(
            rf"\b{re.escape(ingredient_name)}\b",
            re.IGNORECASE,
        )

        adapted_recipe.preparation_steps = [
            pattern.sub(
                lambda match, replacement=replacement_name: replacement,
                step,
            )
            for step in adapted_recipe.preparation_steps
        ]

        if not any(
            replacement_name.casefold() in ingredient.casefold()
            for ingredient in adapted_recipe.ingredients
        ):
            raise RecipeGenerationError

    return adapted_recipe, substitutions

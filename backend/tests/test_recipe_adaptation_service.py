import json
from types import SimpleNamespace

import httpx
import pytest

from backend.app.schemas.recipes import Recipe
from backend.app.services import recipe_generation as service


def make_recipe(ingredients, steps):
    return Recipe(
        recipe_name="Test Recipe",
        ingredients=ingredients,
        preparation_steps=steps,
    )


def mock_ollama(monkeypatch, substitutions):
    def fake_post(*args, **kwargs):
        content = {"substitutions": substitutions}
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {
                "message": {"content": json.dumps(content)}
            },
        )

    monkeypatch.setattr(service.httpx, "post", fake_post)


@pytest.mark.parametrize(
    ("original", "replacement", "expected_ingredient"),
    [
        ("1/4 cup plain yogurt", "coconut milk", "1/4 cup coconut milk"),
        ("1.5 kg chicken", "mushrooms", "1.5 kg mushrooms"),
        ("2 tbsp butter", "olive oil", "2 tbsp olive oil"),
        ("3 cups milk", "soy milk", "3 cups soy milk"),
    ],
)
def test_selected_ingredient_preserves_quantity(
    monkeypatch,
    original,
    replacement,
    expected_ingredient,
):
    recipe = make_recipe(
        [original, "1 cup rice"],
        ["Cook the rice.", f"Add {original.split()[-1]} and stir."],
    )
    original_copy = recipe.model_copy(deep=True)

    mock_ollama(
        monkeypatch,
        [{
            "original_ingredient": original,
            "replacement_ingredient": replacement,
            "reason": "Suitable alternative for this test.",
        }],
    )

    adapted, substitutions = service.adapt_selected_ingredients(
        original_recipe=recipe,
        selected_ingredients=[original],
        restriction_type="preference",
    )

    assert expected_ingredient in adapted.ingredients
    assert "1 cup rice" in adapted.ingredients
    assert replacement in " ".join(adapted.preparation_steps).casefold()
    assert recipe.ingredients == original_copy.ingredients
    assert recipe.preparation_steps == original_copy.preparation_steps
    assert len(substitutions) == 1


def test_multiple_selected_ingredients_are_replaced(
    monkeypatch,
):
    recipe = make_recipe(
        [
            "1/4 cup plain yogurt",
            "1.5 kg chicken",
            "2 tbsp butter",
            "1 cup rice",
        ],
        [
            "Mix the yogurt with the spices.",
            "Cook the chicken until tender.",
            "Add butter and stir well.",
            "Serve with rice.",
        ],
    )

    mock_ollama(
        monkeypatch,
        [
            {
                "original_ingredient": "1/4 cup plain yogurt",
                "replacement_ingredient": "coconut milk",
                "reason": "Creamy alternative.",
            },
            {
                "original_ingredient": "1.5 kg chicken",
                "replacement_ingredient": "mushrooms",
                "reason": "Preference alternative.",
            },
            {
                "original_ingredient": "2 tbsp butter",
                "replacement_ingredient": "olive oil",
                "reason": "Alternative cooking fat.",
            },
        ],
    )

    adapted, substitutions = service.adapt_selected_ingredients(
        original_recipe=recipe,
        selected_ingredients=[
            "1/4 cup plain yogurt",
            "1.5 kg chicken",
            "2 tbsp butter",
        ],
        restriction_type="preference",
    )

    assert adapted.ingredients == [
        "1/4 cup coconut milk",
        "1.5 kg mushrooms",
        "2 tbsp olive oil",
        "1 cup rice",
    ]
    assert adapted.preparation_steps == [
        "Mix the coconut milk with the spices.",
        "Cook the mushrooms until tender.",
        "Add olive oil and stir well.",
        "Serve with rice.",
    ]
    assert len(substitutions) == 3


def test_missing_substitution_is_rejected(monkeypatch):
    recipe = make_recipe(
        ["1 cup milk", "1 cup rice"],
        ["Cook the rice with milk."],
    )

    mock_ollama(
        monkeypatch,
        [{
            "original_ingredient": "1 cup milk",
            "replacement_ingredient": "oat milk",
            "reason": "Alternative.",
        }],
    )

    with pytest.raises(service.RecipeGenerationError):
        service.adapt_selected_ingredients(
            original_recipe=recipe,
            selected_ingredients=["1 cup milk", "1 cup rice"],
            restriction_type="preference",
        )


def test_invalid_model_response_is_rejected(monkeypatch):
    recipe = make_recipe(
        ["1 cup milk"],
        ["Heat the milk."],
    )

    def fake_post(*args, **kwargs):
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {
                "message": {"content": "{invalid json"}
            },
        )

    monkeypatch.setattr(service.httpx, "post", fake_post)

    with pytest.raises(service.RecipeGenerationError):
        service.adapt_selected_ingredients(
            original_recipe=recipe,
            selected_ingredients=["1 cup milk"],
            restriction_type="preference",
        )


def test_model_connection_failure_is_handled(monkeypatch):
    recipe = make_recipe(
        ["1 cup milk"],
        ["Heat the milk."],
    )

    def fake_post(*args, **kwargs):
        raise httpx.ConnectError("Ollama unavailable")

    monkeypatch.setattr(service.httpx, "post", fake_post)

    with pytest.raises(service.RecipeModelUnavailable):
        service.adapt_selected_ingredients(
            original_recipe=recipe,
            selected_ingredients=["1 cup milk"],
            restriction_type="preference",
        )


def test_unknown_selected_ingredient_is_rejected(monkeypatch):
    recipe = make_recipe(
        ["1 cup milk"],
        ["Heat the milk."],
    )

    def unexpected_post(*args, **kwargs):
        raise AssertionError("Ollama should not be called.")

    monkeypatch.setattr(service.httpx, "post", unexpected_post)

    with pytest.raises(ValueError, match="not in the original recipe"):
        service.adapt_selected_ingredients(
            original_recipe=recipe,
            selected_ingredients=["1 cup almond milk"],
            restriction_type="preference",
        )

from fastapi.testclient import TestClient

from backend.app.api import recipes
from backend.app.main import app
from backend.app.schemas.recipes import Recipe

client = TestClient(app)


def sample_recipe():
    return Recipe(
        recipeName="Tomato Pasta",
        ingredients=["2 cups tomatoes", "1 cup pasta", "olive oil"],
        preparationSteps=[
            "Cook the pasta.",
            "Cook tomatoes in olive oil.",
            "Combine and serve.",
        ],
    )


def test_recipe_generation(monkeypatch):
    monkeypatch.setattr(
        recipes,
        "generate_recipe",
        lambda request: sample_recipe(),
    )

    response = client.post(
        "/api/v1/recipes/generate",
        json={
            "ingredients": ["tomato", "pasta", "olive oil"],
            "allergies": [],
            "dietary_preferences": [],
            "cuisine": "Italian",
            "max_prep_time": 30,
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["recipe"]["recipe_name"] == "Tomato Pasta"
    assert data["model"] == "qwen3:1.7b"
    assert data["allergy_check"] == "passed"


def test_recipe_rejected_when_allergen_is_present(monkeypatch):
    monkeypatch.setattr(
        recipes,
        "generate_recipe",
        lambda request: Recipe(
            recipeName="Egg Pasta",
            ingredients=["pasta", "2 eggs"],
            preparationSteps=["Boil pasta and mix in the eggs."],
        ),
    )

    response = client.post(
        "/api/v1/recipes/generate",
        json={
            "ingredients": ["pasta", "tomato"],
            "allergies": ["egg"],
        },
    )

    assert response.status_code == 422
    assert "egg" in response.json()["detail"]["blocked_allergens"]


def test_allergen_instructions_are_checked(monkeypatch):
    monkeypatch.setattr(
        recipes,
        "generate_recipe",
        lambda request: Recipe(
            recipeName="Tomato Pasta",
            ingredients=["pasta", "tomatoes"],
            preparationSteps=["Finish with grated cheese."],
        ),
    )

    response = client.post(
        "/api/v1/recipes/generate",
        json={
            "ingredients": ["pasta", "tomato"],
            "allergies": ["milk"],
        },
    )

    assert response.status_code == 422


def test_unknown_allergy_is_rejected():
    response = client.post(
        "/api/v1/recipes/generate",
        json={
            "ingredients": ["tomato"],
            "allergies": ["unknown allergen"],
        },
    )

    assert response.status_code == 422



def test_recipe_catalog_returns_seed_recipes():
    response = client.get("/api/v1/recipes")

    assert response.status_code == 200
    recipes = response.json()
    assert len(recipes) >= 5
    assert any(item["id"] == "chicken-karahi" for item in recipes)


def test_recipe_detail_returns_original_recipe():
    response = client.get("/api/v1/recipes/chicken-karahi")

    assert response.status_code == 200
    data = response.json()
    assert data["name"] == "Chicken Karahi"
    assert data["ingredients"]
    assert data["preparation_steps"]


def test_recipe_adaptation_returns_original_and_adapted_versions(monkeypatch):
    def fake_adaptation(original_recipe, allergies):
        assert original_recipe.id == "vegetable-biryani"
        assert allergies == ["milk"]
        return (
            Recipe(
                recipeName="Vegetable Biryani",
                ingredients=[
                    "2 cups basmati rice",
                    "1 cup mixed vegetables",
                    "1/2 cup unsweetened coconut yogurt",
                    "biryani spices",
                ],
                preparationSteps=[
                    "Cook the vegetables with the spices.",
                    "Use coconut yogurt in place of dairy yogurt.",
                    "Layer with rice and steam until cooked.",
                ],
            ),
            [
                {
                    "original_ingredient": "plain yogurt",
                    "replacement_ingredient": "unsweetened coconut yogurt",
                    "reason": "A dairy-free alternative with a creamy texture.",
                }
            ],
        )

    monkeypatch.setattr(
        recipes,
        "adapt_existing_recipe",
        fake_adaptation,
    )

    response = client.post(
        "/api/v1/recipes/vegetable-biryani/adapt",
        json={"allergies": ["milk"]},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["original_recipe"]["name"] == "Vegetable Biryani"
    assert data["adapted_recipe"]["recipe_name"] == "Vegetable Biryani"
    assert data["substitutions"][0]["original_ingredient"] == "plain yogurt"
    assert data["allergy_check"] == "passed"
    assert "cross-contact" in data["safety_notice"]


def test_recipe_adaptation_rejects_remaining_selected_allergen(monkeypatch):
    def fake_adaptation(original_recipe, allergies):
        return (
            Recipe(
                recipeName="Vegetable Biryani",
                ingredients=["rice", "yogurt", "vegetables"],
                preparationSteps=["Cook and serve."],
            ),
            [],
        )

    monkeypatch.setattr(
        recipes,
        "adapt_existing_recipe",
        fake_adaptation,
    )

    response = client.post(
        "/api/v1/recipes/vegetable-biryani/adapt",
        json={"allergies": ["milk"]},
    )

    assert response.status_code == 422
    assert "milk" in response.json()["detail"]["blocked_allergens"]


def test_recipe_adaptation_rejects_unknown_allergy():
    response = client.post(
        "/api/v1/recipes/chicken-karahi/adapt",
        json={"allergies": ["unknown allergen"]},
    )

    assert response.status_code == 422


def test_selected_ingredient_adaptation_passes_allergies_and_returns_result(
    monkeypatch,
):
    original = recipes.get_recipe("vegetable-biryani")
    captured = {}

    def fake_adaptation(
        original_recipe,
        selected_ingredients,
        restriction_type,
        allergies=None,
    ):
        captured["allergies"] = allergies
        captured["selected"] = selected_ingredients
        captured["restriction"] = restriction_type

        return (
            Recipe(
                recipe_name="Vegetable Biryani",
                ingredients=[
                    "2 cups basmati rice",
                    "1 cup mixed vegetables",
                    "1/2 cup coconut yogurt",
                    "1 tsp biryani masala",
                ],
                preparation_steps=[
                    "Cook the vegetables with spices.",
                    "Stir in coconut yogurt.",
                    "Layer with rice and steam until cooked.",
                ],
            ),
            [
                {
                    "original_ingredient": "1/2 cup plain yogurt",
                    "replacement_ingredient": "coconut yogurt",
                    "reason": "Dairy-free alternative.",
                }
            ],
        )

    monkeypatch.setattr(
        recipes,
        "adapt_selected_ingredients",
        fake_adaptation,
    )

    response = client.post(
        "/api/v1/recipes/vegetable-biryani/adapt",
        json={
            "selected_ingredients": ["1/2 cup plain yogurt"],
            "restriction_type": "allergy",
            "allergies": ["milk"],
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert captured["allergies"] == ["milk"]
    assert captured["restriction"] == "allergy"
    assert data["allergy_check"] == "passed"
    assert data["original_recipe"]["id"] == original.id
    assert data["adapted_recipe"]["ingredients"][2] == "1/2 cup coconut yogurt"


def test_selected_ingredient_adaptation_rejects_remaining_allergen(
    monkeypatch,
):
    monkeypatch.setattr(
        recipes,
        "adapt_selected_ingredients",
        lambda *args: (
            Recipe(
                recipe_name="Vegetable Biryani",
                ingredients=["rice", "plain yogurt", "vegetables"],
                preparation_steps=["Cook and serve."],
            ),
            [],
        ),
    )

    response = client.post(
        "/api/v1/recipes/vegetable-biryani/adapt",
        json={
            "selected_ingredients": ["1/2 cup plain yogurt"],
            "restriction_type": "allergy",
            "allergies": ["milk"],
        },
    )

    assert response.status_code == 422
    assert "milk" in response.json()["detail"]["blocked_allergens"]


def test_selected_ingredient_adaptation_rejects_allergen_in_instructions(
    monkeypatch,
):
    monkeypatch.setattr(
        recipes,
        "adapt_selected_ingredients",
        lambda *args: (
            Recipe(
                recipe_name="Vegetable Biryani",
                ingredients=["rice", "coconut yogurt", "vegetables"],
                preparation_steps=["Finish with butter before serving."],
            ),
            [],
        ),
    )

    response = client.post(
        "/api/v1/recipes/vegetable-biryani/adapt",
        json={
            "selected_ingredients": ["1/2 cup plain yogurt"],
            "restriction_type": "allergy",
            "allergies": ["milk"],
        },
    )

    assert response.status_code == 422
    assert "milk" in response.json()["detail"]["blocked_allergens"]


def test_plant_based_milk_is_not_classified_as_dairy():
    recipe = Recipe(
        recipe_name="Oat Milk Porridge",
        ingredients=["1 cup oats", "1 cup oat milk"],
        preparation_steps=["Cook oats in oat milk."],
    )

    recipes.validate_recipe_allergens(recipe, ["milk"])


def test_plant_based_milk_does_not_bypass_its_own_allergen():
    recipe = Recipe(
        recipe_name="Soy Milk Porridge",
        ingredients=["1 cup oats", "1 cup soy milk"],
        preparation_steps=["Cook oats in soy milk."],
    )

    try:
        recipes.validate_recipe_allergens(recipe, ["soy"])
    except recipes.AllergenViolation as error:
        assert "soy" in error.allergens
    else:
        raise AssertionError("Soy allergen should have been detected.")




def test_any_selected_ingredient_can_be_adapted_without_allergen_detection(
    monkeypatch,
):
    original = Recipe(
        recipe_name="Chicken Biryani",
        ingredients=[
            "2 lbs chicken thighs",
            "2 tsp garam masala",
            "2 cups basmati rice",
            "1 cup yogurt",
        ],
        preparation_steps=[
            "Season the chicken with garam masala.",
            "Cook the rice.",
            "Mix in the yogurt.",
        ],
    )

    adapted = Recipe(
        recipe_name="Chicken Biryani",
        ingredients=[
            "2 lbs chicken thighs",
            "2 tsp cumin and coriander blend",
            "2 cups basmati rice",
            "1 cup yogurt",
        ],
        preparation_steps=[
            "Season the chicken with cumin and coriander blend.",
            "Cook the rice.",
            "Mix in the yogurt.",
        ],
    )

    captured = {}

    def fake_adaptation(
        original_recipe,
        selected_ingredients,
        restriction_type,
        allergies=None,
    ):
        captured["selected"] = selected_ingredients
        captured["restriction"] = restriction_type
        captured["allergies"] = allergies
        return (
            adapted,
            [
                {
                    "original_ingredient": "2 tsp garam masala",
                    "replacement_ingredient": "cumin and coriander blend",
                    "reason": "A suitable alternative spice blend.",
                }
            ],
        )

    def unexpected_allergen_detection(*args, **kwargs):
        raise AssertionError(
            "Allergen detection must not block ingredient adaptation."
        )

    monkeypatch.setattr(
        recipes,
        "adapt_selected_ingredients",
        fake_adaptation,
    )
    monkeypatch.setattr(
        recipes,
        "infer_ingredient_allergens",
        unexpected_allergen_detection,
        raising=False,
    )

    response = client.post(
        "/api/v1/recipes/adapt",
        json={
            "recipe": original.model_dump(),
            "selected_ingredients": ["2 tsp garam masala"],
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert captured["selected"] == ["2 tsp garam masala"]
    assert captured["restriction"] == "preference"
    assert captured["allergies"] == []
    assert data["allergy_check"] == "not_assessed"
    assert data["detected_allergens"] == []
    assert data["adapted_recipe"]["ingredients"][1] == (
        "2 tsp cumin and coriander blend"
    )
    assert data["adapted_recipe"]["ingredients"][0] == "2 lbs chicken thighs"
    assert data["adapted_recipe"]["ingredients"][2] == "2 cups basmati rice"
    assert data["adapted_recipe"]["ingredients"][3] == "1 cup yogurt"
    assert original.ingredients[1] == "2 tsp garam masala"


def test_selected_ordinary_ingredient_reaches_substitution_service(
    monkeypatch,
):
    called = {}

    def fake_adaptation(
        original_recipe,
        selected_ingredients,
        restriction_type,
        allergies=None,
    ):
        called["selected"] = selected_ingredients
        return (
            Recipe(
                recipe_name="Tomato Pasta",
                ingredients=[
                    "2 cups tomatoes",
                    "1 cup pasta",
                    "1 tbsp olive oil",
                ],
                preparation_steps=[
                    "Cook the pasta.",
                    "Cook tomatoes in olive oil.",
                    "Combine and serve.",
                ],
            ),
            [
                {
                    "original_ingredient": "olive oil",
                    "replacement_ingredient": "butter",
                    "reason": "Alternative cooking fat.",
                }
            ],
        )

    monkeypatch.setattr(
        recipes,
        "adapt_selected_ingredients",
        fake_adaptation,
    )

    response = client.post(
        "/api/v1/recipes/adapt",
        json={
            "recipe": sample_recipe().model_dump(),
            "selected_ingredients": ["olive oil"],
        },
    )

    assert response.status_code == 200
    assert called["selected"] == ["olive oil"]
    assert response.json()["adapted_recipe"]["ingredients"][2] == (
        "1 tbsp olive oil"
    )


def test_adaptation_rejects_ingredient_not_in_generated_recipe():
    response = client.post(
        "/api/v1/recipes/adapt",
        json={
            "recipe": sample_recipe().model_dump(),
            "selected_ingredients": ["2 tsp garam masala"],
        },
    )

    assert response.status_code == 422
    assert "not in the generated recipe" in response.json()["detail"]

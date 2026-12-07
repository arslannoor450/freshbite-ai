from typing import Literal

from pydantic import AliasChoices, BaseModel, Field, model_validator


class RecipeRequest(BaseModel):
    ingredients: list[str] = Field(min_length=1, max_length=30)
    allergies: list[str] = Field(default_factory=list, max_length=20)
    dietary_preferences: list[str] = Field(default_factory=list, max_length=10)
    cuisine: str = Field(default="any", max_length=60)
    max_prep_time: int = Field(default=30, ge=5, le=240)


class Recipe(BaseModel):
    recipe_name: str = Field(
        validation_alias=AliasChoices("recipeName", "recipe_name")
    )
    ingredients: list[str] = Field(min_length=1, max_length=30)
    preparation_steps: list[str] = Field(
        min_length=1,
        max_length=20,
        validation_alias=AliasChoices(
            "preparationSteps",
            "preparation_steps",
        ),
    )


class RecipeGenerationResponse(BaseModel):
    recipe: Recipe
    model: str
    allergy_check: str
    safety_notice: str


class RecipeNameRequest(BaseModel):
    recipe_name: str = Field(min_length=2, max_length=120)


class RecipeAnalysisResponse(BaseModel):
    recipe: Recipe
    model: str
    generation_note: str


class IngredientAdaptRequest(BaseModel):
    recipe: Recipe
    selected_ingredients: list[str] = Field(min_length=1, max_length=30)


class IngredientAdaptationResponse(BaseModel):
    original_recipe: Recipe
    adapted_recipe: Recipe
    substitutions: list["RecipeSubstitution"]
    detected_allergens: list[str]
    model: str
    allergy_check: str
    preservation_note: str
    safety_notice: str


class RecipeCatalogItem(BaseModel):
    id: str
    name: str
    cuisine: str
    description: str
    prep_time_minutes: int
    ingredients: list[str]
    preparation_steps: list[str]
    allergens: list[str]


class RecipeAdaptRequest(BaseModel):
    allergies: list[str] = Field(default_factory=list, max_length=20)
    selected_ingredients: list[str] = Field(default_factory=list, max_length=30)
    restriction_type: Literal[
        "allergy",
        "intolerance",
        "preference",
        "unavailable",
    ] = "preference"

    @model_validator(mode="after")
    def validate_adaptation_request(self):
        if not self.allergies and not self.selected_ingredients:
            raise ValueError("Select at least one ingredient or allergen.")

        if self.restriction_type == "allergy" and not self.allergies:
            raise ValueError(
                "Allergy adaptations require a supported allergen selection."
            )

        return self


class RecipeSubstitution(BaseModel):
    original_ingredient: str
    replacement_ingredient: str
    reason: str


class RecipeAdaptationResponse(BaseModel):
    original_recipe: RecipeCatalogItem
    adapted_recipe: Recipe
    substitutions: list[RecipeSubstitution]
    model: str
    allergy_check: str
    preservation_note: str
    safety_notice: str

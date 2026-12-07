from fastapi import APIRouter, HTTPException

from backend.app.schemas.recipes import (
    IngredientAdaptationResponse,
    IngredientAdaptRequest,
    RecipeAdaptationResponse,
    RecipeAdaptRequest,
    RecipeAnalysisResponse,
    RecipeGenerationResponse,
    RecipeNameRequest,
    RecipeRequest,
)
from backend.app.services.recipe_catalog import get_recipe, list_recipes
from backend.app.services.recipe_generation import (
    OLLAMA_MODEL,
    AllergenViolation,
    RecipeGenerationError,
    RecipeModelUnavailable,
    UnsupportedAllergyError,
    adapt_existing_recipe,
    adapt_selected_ingredients,
    generate_recipe,
    generate_recipe_from_name,
    normalize_allergies,
    validate_recipe_allergens,
)

router = APIRouter(prefix="/recipes", tags=["Recipes"])


@router.get("")
async def read_recipe_catalog():
    return list_recipes()


@router.post("/analyze", response_model=RecipeAnalysisResponse)
async def analyze_recipe_name(request: RecipeNameRequest):
    try:
        recipe = generate_recipe_from_name(request.recipe_name)
    except RecipeModelUnavailable:
        raise HTTPException(
            status_code=503,
            detail="The local recipe model is unavailable.",
        ) from None
    except RecipeGenerationError:
        raise HTTPException(
            status_code=502,
            detail="The model could not generate a valid recipe.",
        ) from None

    return RecipeAnalysisResponse(
        recipe=recipe,
        model=OLLAMA_MODEL,
        generation_note=(
            "This is an AI-generated recipe based on the requested dish. "
            "It may differ from a traditional or family recipe."
        ),
    )


@router.post("/adapt", response_model=IngredientAdaptationResponse)
async def adapt_selected_recipe(request: IngredientAdaptRequest):
    try:
        selected = []
        for requested in request.selected_ingredients:
            match = next(
                (
                    item for item in request.recipe.ingredients
                    if item.casefold() == requested.casefold()
                ),
                None,
            )
            if match is None:
                raise ValueError(
                    "A selected ingredient is not in the generated recipe."
                )
            if match not in selected:
                selected.append(match)

        adapted_recipe, substitutions = adapt_selected_ingredients(
            request.recipe,
            selected,
            "preference",
            [],
        )

    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from None
    except RecipeModelUnavailable:
        raise HTTPException(
            status_code=503,
            detail="The local recipe model is unavailable.",
        ) from None
    except RecipeGenerationError:
        raise HTTPException(
            status_code=502,
            detail="The model could not generate valid ingredient substitutions.",
        ) from None

    return IngredientAdaptationResponse(
        original_recipe=request.recipe,
        adapted_recipe=adapted_recipe,
        substitutions=substitutions,
        detected_allergens=[],
        model=OLLAMA_MODEL,
        allergy_check="not_assessed",
        preservation_note=(
            "The original recipe remains unchanged. Only the adapted copy "
            "contains the proposed substitutions. Unselected ingredients "
            "are preserved by the substitution process."
        ),
        safety_notice=(
            "Allergen safety was not assessed for this adaptation. "
            "AI-generated substitutions are not a medical safety guarantee. "
            "Check ingredient labels, supplier information and cross-contact "
            "risks. Confirm suitability with a qualified healthcare "
            "professional when adapting food for a medical restriction."
        ),
    )


@router.get("/{recipe_id}")
async def read_recipe(recipe_id: str):
    recipe = get_recipe(recipe_id)
    if recipe is None:
        raise HTTPException(status_code=404, detail="Recipe not found.")
    return recipe


@router.post("/{recipe_id}/adapt", response_model=RecipeAdaptationResponse)
async def adapt_recipe(recipe_id: str, request: RecipeAdaptRequest):
    original_recipe = get_recipe(recipe_id)
    if original_recipe is None:
        raise HTTPException(status_code=404, detail="Recipe not found.")

    try:
        selected_groups = normalize_allergies(request.allergies)
        if request.selected_ingredients:
            adapted_recipe, substitutions = adapt_selected_ingredients(
                original_recipe,
                request.selected_ingredients,
                request.restriction_type,
                selected_groups,
            )
        else:
            adapted_recipe, substitutions = adapt_existing_recipe(
                original_recipe,
                request.allergies,
            )

        if selected_groups:
            validate_recipe_allergens(adapted_recipe, selected_groups)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from None
    except UnsupportedAllergyError as error:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Unsupported allergy name.",
                "allergy": str(error),
                "supported_allergies": [
                    "milk", "egg", "peanut", "tree_nuts",
                    "wheat_gluten", "soy", "fish", "shellfish", "sesame",
                ],
            },
        ) from None
    except AllergenViolation as error:
        raise HTTPException(
            status_code=422,
            detail={
                "message": (
                    "The adapted recipe still contains a selected allergen "
                    "and has been rejected."
                ),
                "blocked_allergens": error.allergens,
            },
        ) from None
    except RecipeModelUnavailable:
        raise HTTPException(
            status_code=503,
            detail="The local recipe model is unavailable.",
        ) from None
    except RecipeGenerationError:
        raise HTTPException(
            status_code=502,
            detail="The model returned an invalid adaptation response.",
        ) from None

    return RecipeAdaptationResponse(
        original_recipe=original_recipe,
        adapted_recipe=adapted_recipe,
        substitutions=substitutions,
        model=OLLAMA_MODEL,
        allergy_check="passed" if request.allergies else "not_applicable",
        preservation_note=(
            "The original recipe is unchanged. Only the adapted copy contains "
            "the proposed substitutions. Flavour and texture may differ."
        ),
        safety_notice=(
            "This automated text check cannot guarantee allergy safety. "
            "Always verify every ingredient label, supplier information and "
            "cross-contact risk. Do not use an ingredient if its allergen "
            "status is uncertain."
        ),
    )


@router.post("/generate", response_model=RecipeGenerationResponse)
async def create_recipe(request: RecipeRequest):
    try:
        normalize_allergies(request.allergies)
        recipe = generate_recipe(request)
        validate_recipe_allergens(recipe, request.allergies)
    except UnsupportedAllergyError as error:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Unsupported allergy name.",
                "allergy": str(error),
                "supported_allergies": [
                    "milk", "egg", "peanut", "tree_nuts",
                    "wheat_gluten", "soy", "fish", "shellfish", "sesame",
                ],
            },
        ) from None
    except AllergenViolation as error:
        raise HTTPException(
            status_code=422,
            detail={
                "message": (
                    "The generated recipe contains a declared allergen. "
                    "It has been rejected."
                ),
                "blocked_allergens": error.allergens,
            },
        ) from None
    except RecipeModelUnavailable:
        raise HTTPException(
            status_code=503,
            detail="The local recipe model is unavailable.",
        ) from None
    except RecipeGenerationError:
        raise HTTPException(
            status_code=502,
            detail="The model returned an invalid recipe response.",
        ) from None

    return RecipeGenerationResponse(
        recipe=recipe,
        model=OLLAMA_MODEL,
        allergy_check="passed",
        safety_notice=(
            "Always verify ingredient labels and cross-contact risks. "
            "This automated check cannot guarantee allergy safety."
        ),
    )

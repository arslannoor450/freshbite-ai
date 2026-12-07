from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.ingredients import router as ingredients_router
from backend.app.api.recipes import router as recipes_router

app = FastAPI(
    title="FreshBite AI",
    description=(
        "AI-powered food freshness detection "
        "and allergy-aware recipe generation."
    ),
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(
    ingredients_router,
    prefix="/api/v1",
)


@app.get("/", tags=["General"])
async def root():
    return {
        "project": "FreshBite AI",
        "message": "Welcome to FreshBite AI",
        "status": "running",
    }


@app.get("/health", tags=["General"])
async def health():
    return {
        "status": "healthy",
        "service": "freshbite-api",
    }


app.include_router(recipes_router, prefix="/api/v1")

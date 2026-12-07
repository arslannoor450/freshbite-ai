# FreshBite AI

<div align="center">

# 🥑 FreshBite AI

### Your Intelligent AI-Powered Food Companion

**See your food differently. Understand it. Transform it.**

<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=21&pause=1000&color=22C55E&center=true&vCenter=true&width=650&lines=AI-Powered+Ingredient+Recognition;Intelligent+Food+Freshness+Analysis;Creative+AI+Recipe+Generation;Smarter+Food+Decisions" alt="Animated FreshBite AI tagline" />

<br/>

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![React](https://img.shields.io/badge/React-TypeScript-61DAFB?style=for-the-badge&logo=react&logoColor=black)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)

</div>

---

## About FreshBite AI

FreshBite AI is an intelligent food companion that combines computer vision, deep learning, and generative AI to make everyday food decisions smarter.

From recognizing ingredients in images to assessing food freshness and generating creative recipes, FreshBite AI brings multiple AI capabilities together in one application.

## Features

### 01 — Ingredient Recognition

- Upload or capture a food image.
- AI-powered ingredient identification.
- View recognized ingredients and prediction candidates.
- Explore food items through computer vision.

### 02 — Food Freshness Analysis

- Upload or capture a food image.
- Deep-learning-based freshness classification.
- Fresh and stale prediction categories.
- Confidence scores and visual assessment.

### 03 — AI Recipe Studio

- Generate recipes using AI.
- Create recipes from dish ideas.
- Adapt recipes using available ingredients.
- Support ingredient and allergy-related restrictions.

## Technology Stack

| Layer | Technologies |
|---|---|
| Frontend | React, TypeScript, Vite |
| Backend | Python, FastAPI |
| Deep Learning | PyTorch, Torchvision |
| Computer Vision | MobileNetV2, Image Processing |
| Generative AI | Ollama, Qwen |
| Image Processing | Pillow |

## Architecture

```text
              FRESHBITE AI
                    |
          React + TypeScript
                    |
               FastAPI
                    |
        +-----------+-----------+
        |           |           |
    Ingredient   Freshness    Recipe
   Recognition   Analysis    Generation
        |           |           |
     PyTorch     MobileNetV2   Ollama
        |           |           |
        +-----------+-----------+
                    |
              AI Results
                    |
              User Interface
```

## Project Structure

```text
freshbite-ai/
│
├── backend/
│   ├── app/
│   │   ├── api/
│   │   ├── services/
│   │   └── main.py
│   ├── tests/
│   └── requirements.txt
│
├── frontend/
│   ├── src/
│   ├── public/
│   └── package.json
│
├── models/
│   └── freshness/
│
├── datasets/
├── docs/
└── notebooks/
```

## Installation

### Prerequisites

- Python 3.11
- Node.js and npm
- Ollama

### 1. Clone the repository

```bash
git clone https://github.com/arslannoor450/freshbite-ai.git
cd freshbite-ai
```

### 2. Setup backend

```bash
python3.11 -m venv backend/.venv
backend/.venv/bin/pip install -r backend/requirements.txt
```

### 3. Setup frontend

```bash
npm --prefix frontend install
```

### 4. Setup Ollama

Install Ollama from https://ollama.com/

Pull the required model:

```bash
ollama pull qwen3:1.7b
```

### 5. Start the backend

```bash
backend/.venv/bin/uvicorn backend.app.main:app --reload
```

Backend API:

`http://127.0.0.1:8000`

API documentation:

`http://127.0.0.1:8000/docs`

### 6. Start the frontend

Open another terminal:

```bash
npm --prefix frontend run dev
```

Open the local URL displayed by Vite.

## Testing

Backend tests:

```bash
PYTHONPATH="$PWD" backend/.venv/bin/python -m pytest -q backend/tests
```

Backend lint:

```bash
backend/.venv/bin/ruff check backend/app backend/tests
```

Frontend lint:

```bash
npm --prefix frontend run lint
```

Frontend production build:

```bash
npm --prefix frontend run build
```

## Important Notes

- The freshness classifier provides a visual estimate, not a guarantee of food safety.
- Image-based predictions depend on image quality and the model's training data.
- Recipe generation requires a running Ollama service.
- Model weights and other large assets may need to be obtained separately if they are not included in the repository.

## Future Vision

FreshBite AI aims to bring intelligent food recognition, explainable freshness analysis, and creative recipe intelligence into a unified experience.

---

<div align="center">

### Built with AI, curiosity, and a passion for smarter food technology.

**FreshBite AI — Making Food Intelligence Smarter.**

![GitHub last commit](https://img.shields.io/github/last-commit/Chaman4211/freshbite-ai?style=flat-square)
![GitHub repo size](https://img.shields.io/github/repo-size/Chaman4211/freshbite-ai?style=flat-square)

</div>

"""
API FastAPI pour BurkinaTour AI
Permet au frontend d'envoyer des questions et recevoir des réponses
Code_Yennenga
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
import time
from datetime import datetime

from rag_pipeline import DualRAGPipeline

# Créer l'application FastAPI
app = FastAPI(
    title="🇧🇫 Faso Tour Assistant API",
    description="Assistant touristique intelligent - Mode Standard/Léger",
    version="1.0.0"
)

# CORS (pour que le frontend PWA puisse appeler l'API)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialiser le pipeline
print("\n Démarrage de l'API...")
pipeline = DualRAGPipeline()
print(" API prête!\n")

# Modèles de données
class QuestionRequest(BaseModel):
    """Requête avec une question"""
    question: str
    force_mode: Optional[str] = None  # "standard" ou "lite"
    top_k: Optional[int] = 5

    class Config:
        json_schema_extra = {
            "example": {
                "question": "Quels sont les sites UNESCO au Burkina Faso ?",
                "force_mode": "standard",
                "top_k": 5
            }
        }

class Source(BaseModel):
    """Une source de document"""
    title: str
    source: str
    category: str
    score: float

class QuestionResponse(BaseModel):
    """Réponse à une question"""
    answer: str
    sources: List[Source]
    mode: str
    model: str
    response_time: float
    timestamp: str

# Routes de l'API
@app.get("/")
async def root():
    """Page d'accueil de l'API"""
    return {
        "message": "🇧🇫 Faso Tour Assistant - API Active",
        "team": "Code_Yennenga",
        "description": "Assistant touristique intelligent du Burkina Faso",
        "modes": {
            "standard": "Mistral-7B - Réponses détaillées (8GB RAM)",
            "lite": "Phi-2 - Réponses rapides (4GB RAM)"
        },
        "endpoints": {
            "POST /ask": "Poser une question",
            "GET /health": "Santé de l'API",
            "GET /stats": "Statistiques",
            "GET /docs": "Documentation Swagger"
        }
    }

@app.post("/ask", response_model=QuestionResponse)
async def ask_question(request: QuestionRequest):
    """
    Pose une question sur le tourisme burkinabè
    
    - **question**: Votre question en français
    - **force_mode**: "standard" ou "lite" (optionnel)
    - **top_k**: Nombre de documents (1-10)
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question vide")
    
    start_time = time.time()
    
    try:
        # Appeler le pipeline RAG
        result = pipeline.answer_question(
            question=request.question,
            force_mode=request.force_mode,
            top_k=request.top_k
        )
        
        response_time = time.time() - start_time
        
        # Formater les sources
        sources = [
            Source(
                title=src['title'],
                source=src['source'],
                category=src['category'],
                score=src.get('score', 0.0)
            )
            for src in result['sources']
        ]
        
        return QuestionResponse(
            answer=result['answer'],
            sources=sources,
            mode=result['mode'],
            model=result['model'],
            response_time=round(response_time, 2),
            timestamp=datetime.now().isoformat()
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Erreur: {str(e)}"
        )

@app.get("/health")
async def health():
    """Vérifie que l'API fonctionne"""
    stats = pipeline.get_stats()
    
    return {
        "status": "healthy",
        "team": "Code_Yennenga",
        "corpus_full": stats['full'],
        "corpus_lite": stats['lite'],
        "recommended_mode": stats['recommended_mode'],
        "ram_available_gb": stats['available_ram_gb']
    }

@app.get("/stats")
async def stats():
    """Statistiques du système"""
    stats = pipeline.get_stats()
    
    return {
        "corpus": {
            "full": stats['full'],
            "lite": stats['lite']
        },
        "system": {
            "recommended_mode": stats['recommended_mode'],
            "ram_available_gb": stats['available_ram_gb']
        }
    }

# Point d'entrée
if __name__ == "__main__":
    import uvicorn
    print("\n Lancement du serveur API..")
    uvicorn.run(app, host="0.0.0.0", port=8000)
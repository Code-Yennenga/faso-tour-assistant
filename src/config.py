"""
Configuration du système RAG
Code_Yennenga - BurkinaTour AI
"""
from pathlib import Path

# Où est le projet ?
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CHROMA_DB_DIR = PROJECT_ROOT / "chroma_db"

# Créer les dossiers s'ils n'existent pas
DATA_DIR.mkdir(exist_ok=True)
CHROMA_DB_DIR.mkdir(exist_ok=True)

# Quels modèles d'IA utiliser ?
STANDARD_MODEL = "mistral"  # Pour ordi puissant (8GB RAM)
LITE_MODEL = "phi"          # Pour petit ordi (4GB RAM)

# Combien de documents chercher ?
TOP_K_DOCUMENTS = 5

# Noms des collections ChromaDB
COLLECTION_FULL = "burkina_tourism_full"
COLLECTION_LITE = "burkina_tourism_lite"

print("✅ Configuration chargée !")
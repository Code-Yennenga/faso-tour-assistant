\# Backend RAG - Faso Tour Assistant



\*\*Membre 2: Wendtoin - Code\_Yennenga 👑\*\*



\## 🎯 Mon rôle

Créer le système RAG (Retrieval-Augmented Generation) qui répond aux questions sur le tourisme burkinabè.



\## 🛠️ Technologies

\- \*\*Embeddings\*\*: sentence-transformers (multilingual)

\- \*\*Vector DB\*\*: ChromaDB

\- \*\*LLM\*\*: Mistral-7B (standard) + Phi-2 (léger)

\- \*\*API\*\*: FastAPI



\## 📦 Installation

```bash

\# Activer venv

venv\\Scripts\\activate



\# Installer dépendances

pip install -r requirements.txt



\# Installer Ollama + modèles

ollama pull mistral

ollama pull phi

```



\## 🚀 Lancer l'API

```bash

cd src

python api.py

```



API sur: http://localhost:8000

Docs: http://localhost:8000/docs



\## 📊 Indexer le corpus

```bash

cd src

python index\_corpus.py

```



\## ✅ Tests

```bash

python embeddings.py

python vector\_store.py

python llm\_interface.py

python rag\_pipeline.py

```



\## 🔗 Intégration Frontend



\*\*Endpoint principal:\*\*

```

POST http://localhost:8000/ask

Body: {"question": "Sites UNESCO ?", "force\_mode": "lite"}

```



\*\*Réponse:\*\*

```json

{

&nbsp; "answer": "...",

&nbsp; "sources": \[...],

&nbsp; "mode": "lite",

&nbsp; "model": "phi"

}

```



\## 📁 Structure

```

src/

├── config.py          # Configuration

├── embeddings.py      # Génération vecteurs

├── mode\_manager.py    # Détection RAM

├── vector\_store.py    # ChromaDB

├── llm\_interface.py   # Mistral/Phi

├── rag\_pipeline.py    # Orchestration

├── api.py             # FastAPI

└── index\_corpus.py    # Indexation

```



\## 🎯 État: ✅ COMPLET



\- \[x] Tous les modules créés

\- \[x] API fonctionnelle

\- \[x] Tests validés

\- \[ ] Attendre corpus de Membre 1

\- \[ ] Indexer corpus complet

\- \[ ] Intégration avec PWA (Membre 3)


"""
Interface pour communiquer avec les LLMs (Mistral et Phi)
Code_Yennenga - BurkinaTour AI
"""
import ollama
from config import STANDARD_MODEL, LITE_MODEL

class DualLLMInterface:
    """Gère les appels à Mistral (standard) et Phi (léger)"""
    
    def __init__(self):
        """Initialise l'interface"""
        self.models = {
            'standard': STANDARD_MODEL,  # mistral
            'lite': LITE_MODEL           # phi
        }
        print(f"✅ Interface LLM prête: {self.models}")
    
    def generate_answer(self, question, context_documents, mode="standard"):
        """
        Génère une réponse à partir de la question et du contexte
        
        Args:
            question: Question de l'utilisateur
            context_documents: Documents trouvés par la recherche
            mode: "standard" ou "lite"
            
        Returns:
            Dict avec 'answer', 'sources', 'mode', 'model'
        """
        # Choisir le modèle
        model = self.models[mode]
        
        # Construire le contexte
        context = self._build_context(context_documents, mode)
        
        # Créer le prompt
        prompt = self._create_prompt(question, context, mode)
        
        print(f"\n🤖 Génération réponse avec {model} (mode {mode.upper()})...")
        
        try:
            # Appeler Ollama
            response = ollama.chat(
                model=model,
                messages=[
                    {
                        'role': 'system',
                        'content': self._get_system_prompt(mode)
                    },
                    {
                        'role': 'user',
                        'content': prompt
                    }
                ]
            )
            
            answer = response['message']['content']
            print("✅ Réponse générée")
            
        except Exception as e:
            print(f"❌ Erreur: {e}")
            answer = "Désolé, impossible de générer une réponse pour le moment."
        
        # Extraire sources
        sources = [
            {
                'title': doc['title'],
                'source': doc['source'],
                'category': doc['category'],
                'score': doc.get('score', 0)
            }
            for doc in context_documents
        ]
        
        return {
            'answer': answer,
            'sources': sources,
            'mode': mode,
            'model': model
        }
    
    def _get_system_prompt(self, mode):
        """Prompt système selon le mode"""
        if mode == "standard":
            return """Tu es un guide touristique expert du Burkina Faso.
Réponds en français de manière détaillée, chaleureuse et professionnelle.
Fournis des informations complètes et cite tes sources."""
        else:
            return """Tu es un assistant touristique du Burkina Faso.
Réponds en français de façon concise et claire.
Va droit au but avec les informations essentielles."""
    
    def _create_prompt(self, question, context, mode):
        """Crée le prompt pour le LLM"""
        if mode == "standard":
            return f"""Contexte (Documents sur le tourisme burkinabè):

{context}

---

Question: {question}

Instructions:
- Réponds de manière complète en te basant sur le contexte
- Cite les sources quand c'est pertinent
- Sois chaleureux et professionnel

Réponse:"""
        else:
            return f"""Contexte: {context}

Question: {question}

Réponds de façon concise en français. Informations clés uniquement.

Réponse:"""
    
    def _build_context(self, documents, mode):
        """Construit le contexte à partir des documents"""
        max_length = 2000 if mode == "standard" else 800
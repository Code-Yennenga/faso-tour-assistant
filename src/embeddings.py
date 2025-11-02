"""
Module pour transformer des textes en vecteurs de nombres
Code_Yennenga - BurkinaTour AI
"""
from sentence_transformers import SentenceTransformer
import numpy as np

class EmbeddingGenerator:
    """Transforme des phrases en vecteurs pour comparer leur similarité"""
    
    def __init__(self):
        """Charge le modèle au démarrage"""
        print("⏳ Chargement du modèle d'embeddings...")
        
        # Charge le modèle multilingue (français + anglais)
        self.model = SentenceTransformer(
            'paraphrase-multilingual-MiniLM-L12-v2'
        )
        
        print("✅ Modèle d'embeddings chargé !")
    
    def encode(self, texte):
        """
        Transforme un texte en vecteur de nombres
        
        Exemple:
            "Hôtel à Ouaga" → [0.1, 0.5, 0.2, ...]
        """
        return self.model.encode(texte, normalize_embeddings=True)
    
    def encode_query(self, question):
        """Transforme une question en vecteur"""
        return self.encode(question)


# TEST du module
if __name__ == "__main__":
    print("\n🧪 TEST MODULE EMBEDDINGS\n")
    
    # Créer le générateur
    gen = EmbeddingGenerator()
    
    # Tester avec 2 phrases similaires
    phrase1 = "Hôtel à Ouagadougou"
    phrase2 = "Hébergement à Ouaga"
    
    # Transformer en vecteurs
    vec1 = gen.encode(phrase1)
    vec2 = gen.encode(phrase2)
    
    print(f"\nPhrase 1: {phrase1}")
    print(f"Vecteur: {vec1[:5]}... (384 dimensions)")
    
    print(f"\nPhrase 2: {phrase2}")
    print(f"Vecteur: {vec2[:5]}... (384 dimensions)")
    
    # Calculer similarité
    similarite = np.dot(vec1, vec2)
    print(f"\n🔍 Similarité: {similarite:.3f} (proche de 1 = très similaires)")
    
    print("\n✅ Test réussi !")
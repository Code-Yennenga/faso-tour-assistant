"""
Pipeline RAG complet - Coordonne tout le système
Code_Yennenga - BurkinaTour AI
"""
from embeddings import EmbeddingGenerator
from vector_store import DualVectorStore
from llm_interface import DualLLMInterface
from mode_manager import ModeManager

class DualRAGPipeline:
    """Pipeline RAG qui orchestre tout le système"""
    
    def __init__(self):
        """Initialise tous les composants"""
        print("\n" + "="*60)
        print("🚀 INITIALISATION PIPELINE RAG DUAL MODE")
        print("   Code_Yennenga - BurkinaTour AI")
        print("="*60)
        
        # Initialiser les composants
        self.embedder = EmbeddingGenerator()
        self.vector_store = DualVectorStore()
        self.llm = DualLLMInterface()
        self.mode_manager = ModeManager()
        
        print("\n" + "="*60)
        print("✅ PIPELINE PRÊT")
        print("="*60 + "\n")
    
    def answer_question(self, question, force_mode=None, top_k=5):
        """
        Répond à une question
        
        Args:
            question: Question de l'utilisateur
            force_mode: Forcer "standard" ou "lite" (None = auto)
            top_k: Nombre de documents à récupérer
            
        Returns:
            Dict avec answer, sources, mode, model
        """
        print(f"\n{'='*60}")
        print(f"❓ QUESTION: {question}")
        print(f"{'='*60}\n")
        
        # Déterminer le mode
        if force_mode:
            mode = force_mode
            print(f"🔧 Mode forcé: {mode.upper()}")
        else:
            config = self.mode_manager.get_mode_config()
            mode = config['mode']
            print(f"🤖 Mode auto: {mode.upper()}")
        
        # 1. Encoder la question
        print(f"\n1️⃣ Encodage de la question...")
        query_embedding = self.embedder.encode_query(question)
        print(f"   ✅ Embedding généré")
        
        # 2. Rechercher documents similaires
        print(f"\n2️⃣ Recherche documents similaires...")
        collection = "lite" if mode == "lite" else "full"
        documents = self.vector_store.search(
            query_embedding=query_embedding,
            collection_type=collection,
            top_k=top_k
        )
        print(f"   ✅ {len(documents)} documents trouvés")
        
        if documents:
            print(f"\n   📄 Top 3 documents:")
            for i, doc in enumerate(documents[:3], 1):
                print(f"      {i}. {doc['title']} (score: {doc['score']:.3f})")
        
        # 3. Générer la réponse
        print(f"\n3️⃣ Génération de la réponse...")
        result = self.llm.generate_answer(
            question=question,
            context_documents=documents,
            mode=mode
        )
        
        print(f"\n{'='*60}")
        print("✅ TRAITEMENT TERMINÉ")
        print(f"{'='*60}\n")
        
        return result
    
    def get_stats(self):
        """Statistiques du système"""
        return {
            **self.vector_store.get_stats(),
            'recommended_mode': self.mode_manager.recommended_mode,
            'available_ram_gb': round(self.mode_manager.available_ram, 1)
        }


# TEST
if __name__ == "__main__":
    print("\n🧪 TEST PIPELINE RAG COMPLET\n")
    
    # Initialiser le pipeline
    pipeline = DualRAGPipeline()
    
    # Afficher stats
    stats = pipeline.get_stats()
    print(f"\n📊 Statistiques:")
    print(f"   Corpus FULL: {stats['full']} documents")
    print(f"   Corpus LITE: {stats['lite']} documents")
    print(f"   Mode recommandé: {stats['recommended_mode'].upper()}")
    print(f"   RAM disponible: {stats['available_ram_gb']} GB")
    
    # Tester une question (si des docs existent)
    if stats['full'] > 0 or stats['lite'] > 0:
        print("\n" + "="*60)
        print("TEST AVEC UNE VRAIE QUESTION")
        print("="*60)
        
        result = pipeline.answer_question(
            "Sites UNESCO au Burkina Faso ?",
            force_mode="standard"
        )
        
        print(f"\n💬 Réponse ({result['mode'].upper()}):")
        print(result['answer'][:300] + "...")
    else:
        print("\n⚠️  Aucun document indexé. Pipeline prêt mais base vide.")
    
    print("\n✅ Test terminé !")
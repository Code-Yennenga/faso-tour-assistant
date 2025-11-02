"""
Base de données vectorielle avec ChromaDB
Stocke les documents et permet de chercher par similarité
Code_Yennenga - BurkinaTour AI
"""
import chromadb
from pathlib import Path
from config import CHROMA_DB_DIR, COLLECTION_FULL, COLLECTION_LITE, TOP_K_DOCUMENTS

class DualVectorStore:
    """
    Gère 2 collections ChromaDB:
    - FULL: Tous les documents (mode standard)
    - LITE: Documents essentiels (mode léger)
    """
    
    def __init__(self):
        """Initialise ChromaDB"""
        print(f"\n🔄 Initialisation ChromaDB...")
        
        # Créer dossier si n'existe pas
        CHROMA_DB_DIR.mkdir(parents=True, exist_ok=True)
        
        # Client ChromaDB
        self.client = chromadb.PersistentClient(path=str(CHROMA_DB_DIR))
        
        # Collection FULL
        try:
            self.collection_full = self.client.get_collection(name=COLLECTION_FULL)
            print(f"✅ Collection FULL: {self.collection_full.count()} documents")
        except:
            self.collection_full = self.client.create_collection(name=COLLECTION_FULL)
            print(f"✅ Collection FULL créée (vide)")
        
        # Collection LITE
        try:
            self.collection_lite = self.client.get_collection(name=COLLECTION_LITE)
            print(f"✅ Collection LITE: {self.collection_lite.count()} documents")
        except:
            self.collection_lite = self.client.create_collection(name=COLLECTION_LITE)
            print(f"✅ Collection LITE créée (vide)")
    
    def add_documents(self, documents, embeddings, collection_type="full"):
        """
        Ajoute des documents dans une collection
        
        Args:
            documents: Liste de dicts avec 'id', 'title', 'content', 'source'
            embeddings: Liste des vecteurs correspondants
            collection_type: "full" ou "lite"
        """
        collection = (
            self.collection_full if collection_type == "full"
            else self.collection_lite
        )
        
        print(f"\n📥 Ajout de {len(documents)} documents dans {collection_type.upper()}...")
        
        # Préparer les données
        ids = [str(doc['id']) for doc in documents]
        texts = [doc['content'] for doc in documents]
        metadatas = [
            {
                'title': doc.get('title', 'Sans titre'),
                'source': doc.get('source', 'Inconnu'),
                'category': doc.get('category', 'general')
            }
            for doc in documents
        ]
        
        # Ajouter à ChromaDB
        collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas
        )
        
        print(f"✅ {len(documents)} documents ajoutés")
    
    def search(self, query_embedding, collection_type="full", top_k=TOP_K_DOCUMENTS):
        """
        Cherche les documents les plus similaires
        
        Args:
            query_embedding: Vecteur de la question
            collection_type: "full" ou "lite"
            top_k: Nombre de résultats
            
        Returns:
            Liste de documents pertinents
        """
        collection = (
            self.collection_full if collection_type == "full"
            else self.collection_lite
        )
        
        # Chercher
        results = collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k
        )
        
        # Formater
        documents = []
        for i in range(len(results['ids'][0])):
            doc = {
                'id': results['ids'][0][i],
                'content': results['documents'][0][i],
                'title': results['metadatas'][0][i]['title'],
                'source': results['metadatas'][0][i]['source'],
                'category': results['metadatas'][0][i]['category'],
                'score': 1 - results['distances'][0][i]  # Distance → Score
            }
            documents.append(doc)
        
        return documents
    
    def get_stats(self):
        """Statistiques des collections"""
        return {
            'full': self.collection_full.count(),
            'lite': self.collection_lite.count()
        }


# TEST
if __name__ == "__main__":
    print("\n🧪 TEST VECTOR STORE\n")
    
    from embeddings import EmbeddingGenerator
    
    # Créer des docs de test
    test_docs = [
        {
            'id': 'doc1',
            'title': 'Ruines de Loropéni',
            'content': 'Les Ruines de Loropéni sont un site UNESCO au Burkina Faso.',
            'source': 'https://unesco.org',
            'category': 'unesco'
        },
        {
            'id': 'doc2',
            'title': 'Parc Arly',
            'content': 'Le Parc National d\'Arly abrite des éléphants et des lions.',
            'source': 'https://ontb.bf',
            'category': 'parc'
        }
    ]
    
    # Générer embeddings
    print("Génération des embeddings...")
    embedder = EmbeddingGenerator()
    embeddings = embedder.encode([doc['content'] for doc in test_docs])
    
    # Créer vector store
    store = DualVectorStore()
    
    # Ajouter docs
    store.add_documents(test_docs, embeddings.tolist(), "full")
    
    # Tester recherche
    print("\n🔍 Test recherche: 'sites UNESCO Burkina'")
    query = "sites UNESCO Burkina"
    query_emb = embedder.encode_query(query)
    
    results = store.search(query_emb, "full", top_k=2)
    
    print(f"\n📋 {len(results)} résultats:")
    for i, doc in enumerate(results, 1):
        print(f"\n{i}. {doc['title']} (score: {doc['score']:.3f})")
        print(f"   {doc['content'][:60]}...")
    
    # Stats
    stats = store.get_stats()
    print(f"\n📊 Stats: FULL={stats['full']} docs, LITE={stats['lite']} docs")
    
    print("\n✅ Test réussi !")
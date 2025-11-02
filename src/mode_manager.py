"""
Détecte la RAM et recommande le mode optimal (Standard ou Léger)
Code_Yennenga - BurkinaTour AI
"""
import psutil

class ModeManager:
    """Gère les modes Standard (Mistral) et Léger (Phi)"""
    
    def __init__(self):
        """Détecte la RAM disponible"""
        # RAM disponible en GB
        self.available_ram = psutil.virtual_memory().available / (1024**3)
        self.total_ram = psutil.virtual_memory().total / (1024**3)
        
        # Recommander le mode
        if self.available_ram >= 8:
            self.recommended_mode = "standard"
        else:
            self.recommended_mode = "lite"
        
        print(f"💾 RAM totale: {self.total_ram:.1f} GB")
        print(f"💾 RAM disponible: {self.available_ram:.1f} GB")
        print(f"✅ Mode recommandé: {self.recommended_mode.upper()}")
    
    def get_mode_config(self, mode=None):
        """
        Retourne la config pour un mode
        Si mode=None, utilise le mode recommandé
        """
        if mode is None:
            mode = self.recommended_mode
        
        if mode == "standard":
            return {
                'mode': 'standard',
                'llm_model': 'mistral',
                'description': '🌐 Mode Standard - Réponses détaillées',
                'ram_required': '8 GB'
            }
        else:
            return {
                'mode': 'lite',
                'llm_model': 'phi',
                'description': '📴 Mode Léger - Réponses rapides',
                'ram_required': '4 GB'
            }


# TEST
if __name__ == "__main__":
    print("\n🧪 TEST MODE MANAGER\n")
    
    manager = ModeManager()
    
    print("\n📋 Config MODE STANDARD:")
    config_std = manager.get_mode_config("standard")
    for key, value in config_std.items():
        print(f"   {key}: {value}")
    
    print("\n📋 Config MODE LÉGER:")
    config_lite = manager.get_mode_config("lite")
    for key, value in config_lite.items():
        print(f"   {key}: {value}")
    
    print("\n✅ Test réussi !")
from service.RequestRoutingService import RequestRoutingService




# ---- Initialisation du service de routage (orchestrateur des filtres) ----
router_service = RequestRoutingService()




# ---- Traitement d'une requête ----
if __name__ == "__main__":
    test = "Peux-tu corriger cette fonction Python et expliquer chaque étape ?"
    label, provenance = router_service.route_request(test)
    print(f"Routage : {label} (par {provenance})")


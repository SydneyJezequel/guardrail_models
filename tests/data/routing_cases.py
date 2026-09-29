"""
Jeux de requêtes de test pour le routeur, organisés par label.
"""

"""
Ces cas servent à :
1. Valider le comportement du pipeline complet (tests/test_routing_service.py).
2. Calibrer les seuils et regex du filtre heuristique (tests/test_heuristics_filter.py) :
   Si un cas listé ici échoue :
   - Ce n'est pas forcément un bug.
   - Cela peut vouloir dire que SEUIL_DE_COMPLEXITE, SEUIL_DE_SIMPLICITE,
   COMPLEX_QUERY_TERMS, SIMPLE_QUERY_TERMS ou CONNECTORS doivent être
   ajustés dans config/parameters.py.
"""




# --- Cas simples (A assigner au SLM) ---
SIMPLE_CASES = [
    "Quelle est l'adresse de la banque ?",
    "Quels sont vos horaires d'ouverture ?",
    "Puis-je obtenir un relevé de compte ?",
    "Comment rééditer mon code secret ?",
    "Où puis-je trouver un distributeur automatique ?",
    "Comment accéder à mon espace client en ligne ?",
    "À quoi sert la carte bancaire à débit immédiat ?",
    "Quels sont les frais de retrait dans un distributeur hors réseau ?",
    "Puis-je payer avec Apple Pay ?",
    "Mon compte est-il actif ?",
]




# --- Etiquettes escaladé à l'étage supérieur (ni SLM , ni LLM) ---
MODEREE_CASES = [
    "Je souhaite ouvrir un compte joint mais j'hésite entre une formule "
    "classique et premium, pouvez-vous m'expliquer la différence ?",
    "Mon application mobile ne s'ouvre plus, dois-je la désinstaller ou "
    "existe-t-il une autre solution ?",
    "J'ai perdu ma carte bleue et j'aimerais savoir comment la bloquer au "
    "plus vite et en commander une nouvelle.",
    "Puis-je effectuer un virement international depuis mon application ?",
    "Comment modifier mon plafond de paiement temporairement pour 2 semaines ?",
    "Je souhaite changer l'adresse liée à mon compte, comment procéder et "
    "combien de temps cela prend-il ?",
    "Quels justificatifs dois-je fournir pour ouvrir un livret A ?",
    "Mon chéquier ne fonctionne pas, puis-je en commander un nouveau ou "
    "est-ce qu'il est possible de régler cela directement en agence ?",
]




# --- Cas complexes (A assigner au LLM)  ---
COMPLEXE_CASES = [
    "Je souhaite transférer des fonds vers un compte à l'étranger, mais la "
    "devise n'est pas proposée, quels sont les frais appliqués, quel taux "
    "de change est utilisé et est-ce possible depuis un compte professionnel ?",
    "J'ai constaté plusieurs opérations suspectes sur mon compte, dont "
    "certaines proviennent de pays différents ; pouvez-vous m'aider à "
    "analyser ces transactions et lancer une enquête ?",
    "Je souhaite mettre en place une délégation de pouvoir pour la gestion "
    "quotidienne de mes comptes d'entreprise, tout en maintenant un "
    "contrôle sur les transactions supérieures à 5 000 euros, comment cela "
    "fonctionne-t-il et quels documents dois-je fournir ?",
    "Je prépare une succession et je voudrais connaître les meilleures "
    "stratégies pour optimiser la fiscalité sur la transmission de mon "
    "patrimoine à plusieurs bénéficiaires tout en respectant la "
    "réglementation en vigueur.",
    "J'ai plusieurs contrats d'assurance-vie, PEA et comptes titres sur "
    "différents établissements, pouvez-vous m'indiquer les démarches pour "
    "regrouper ces produits chez vous, les impacts fiscaux potentiels et "
    "les modalités de transfert ?",
    "Suite à un déménagement à l'étranger, je voudrais transformer mon "
    "compte courant en compte non-résident et obtenir des informations sur "
    "les obligations fiscales associées, pouvez-vous m'indiquer la "
    "démarche détaillée ?",
    "Dans le cadre d'un financement immobilier, pouvez-vous me fournir une "
    "simulation intégrant les taux variables, assurances et les "
    "différentes garanties exigées selon mon profil ?",
    "J'ai subi un sinistre habitation, comment déclarer l'incident, quels "
    "documents dois-je envoyer, et pouvez-vous me donner un aperçu du "
    "processus d'indemnisation et des délais ?",
]




# --- Cas ambigus (ni clairement simples ni clairement complexes) ---
# Ils testent la cascade vers l'étage ML / SLM une fois le bug
AMBIGUOUS_CASES = [
    "J'ai une question sur mon compte, c'est un peu particulier, "
    "pouvez-vous m'aider ?",
    "Il y a un souci avec mon dossier, je ne sais pas trop comment "
    "l'expliquer.",
]




# --- Cas limites de robustesse ---
# Ils ne doivent pas faire planter le pipeline, quel que soit le label retourné.
EDGE_CASES = [
    "",
    "?",
    "aide",
    "QUELS SONT VOS HORAIRES D'OUVERTURE ?",
    "kel son voter horaire d ouverture svp",
    "Can I get a relevé de compte please ?",
    "Mes horaires svp ?? 🏦💳",
    "Succession, fiscalité, patrimoine, réglementation : quels sont vos horaires ?",
    "Optimisation fiscale succession multi-bénéficiaires ?",
]


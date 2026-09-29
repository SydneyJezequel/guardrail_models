from flask import Flask, request, render_template_string
from service.RequestRoutingService import RequestRoutingService






# ---- Initialisation du service de routage (orchestrateur des filtres) ----
router_service = RequestRoutingService()




# ---- Initialisation de l'IHM ----
app = Flask(__name__)

PAGE = """
<!doctype html>
<html lang="fr">


<head>
  <meta charset="utf-8">
  <title>Guardrail Models — Routeur de requêtes</title>
  <style>
    body { font-family: sans-serif; max-width: 700px; margin: 40px auto; padding: 0 20px; }
    textarea { width: 100%; font-size: 1rem; padding: 8px; box-sizing: border-box; }
    button { margin-top: 10px; padding: 8px 20px; font-size: 1rem; cursor: pointer; }
    .result { margin-top: 20px; padding: 15px; border-radius: 6px; background: #f0f0f0; }
    .label { font-weight: bold; font-size: 1.2rem; }
    .label.LLM { color: #b30000; }
    .label.SLM { color: #007a33; }
  </style>
</head>


<body>

  <h1>Guardrail Models</h1>
  
  <p>Tapez une requête pour voir vers quel étage elle est routée (Heuristique &rarr; ML Embedding &rarr; Petit LLM).</p>
  
  <form method="post">
    <textarea name="query" rows="4" placeholder="Ex : Corrige cette fonction Python et explique chaque étape.">{{ query or '' }}</textarea><br>
    <button type="submit">Router la requête</button>
  </form>
  
  {% if result %}
  <div class="result">
    <p>Label prédit : <span class="label {{ result[0] }}">{{ result[0] }}</span></p>
    <p>Étage ayant tranché : {{ result[1] }}</p>
  </div>
  {% endif %}

</body>
</html>
"""




@app.route("/", methods=["GET", "POST"])
def index():
    """ Gestion des requêtes """
    result = None
    query = None
    if request.method == "POST":
        query = request.form.get("query", "").strip()
        if query:
            result = router_service.route_request(query)
    return render_template_string(PAGE, result=result, query=query)




if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)


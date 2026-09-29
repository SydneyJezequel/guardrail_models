from transformers import pipeline
from config.parameters import SLM_MODEL, SLM_MODEL_TASK
from config.paths import resolve






class SlmClassifier:
    """ SLM fine-tuné pour classifier du texte """



    def __init__(self, model_name=SLM_MODEL):
        """ Constructeur """
        self.llm = pipeline(SLM_MODEL_TASK, model=resolve(model_name))



    def slm_classify(self, text):
        """ Classifie le texte et retourne la prédiction (SLM ou LLM) """
        result = self.llm(text)
        return result[0]['label']


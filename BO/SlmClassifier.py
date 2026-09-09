from transformers import pipeline
from config.parameters import SLM_MODEL, SLM_MODEL_TASK






class SlmClassifier:
    """ SLM distillé pour classifier du texte """



    def __init__(self, model_name=SLM_MODEL):
        """ Constructeur """
        self.llm = pipeline(SLM_MODEL_TASK, model=model_name)



    def slm_classify(self, text):
        """Classifie le texte donné et retourne le résultat"""
        return self.llm(text)


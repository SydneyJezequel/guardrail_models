import os



# Racine du projet :
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))



def resolve(relative_path: str) -> str:
    """ Transforme un chemin relatif en chemin absolu. """
    return os.path.join(PROJECT_ROOT, relative_path)


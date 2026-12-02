# ------------------------------------------------------------
# Preprocesamiento de texto
# ------------------------------------------------------------
# Es el mismo preprocesamiento del notebook del chatbot: normalización, tokenización,
# eliminación de stopwords y stemming. Vive en un módulo aparte porque el vectorizador
# guardado lo usa como tokenizador, de forma que la API y el notebook procesan el texto
# exactamente igual.

import re
import unicodedata

import nltk
from nltk.tokenize import RegexpTokenizer
from nltk.stem import SnowballStemmer
from nltk.corpus import stopwords

nltk.download("stopwords", quiet=True)

tokenizer = RegexpTokenizer(r"\w+")
stemmer = SnowballStemmer("english")

# Se dejan las negaciones porque cambian el sentido del mensaje
STOPWORDS = set(stopwords.words("english")) - {"no", "not", "nor"}


def normalizar_texto(texto):
    """
    Convierte el texto a minúsculas, elimina acentos y caracteres especiales.
    """
    texto = texto.lower()
    texto = unicodedata.normalize("NFD", texto)
    texto = texto.encode("ascii", "ignore").decode("utf-8")
    texto = re.sub(r"[^a-zñ0-9\s]", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto


def tokenizar_y_stem(texto):
    """
    Tokeniza el texto, quita las palabras conectoras y aplica stemming.
    """
    texto = normalizar_texto(texto)
    tokens = [token for token in tokenizer.tokenize(texto) if token not in STOPWORDS]
    stems = [stemmer.stem(token) for token in tokens]
    return tokens, stems


def stems(texto):
    """
    Devuelve solo los stems del texto; es el tokenizador que usa Bag of Words.
    """
    return tokenizar_y_stem(texto)[1]

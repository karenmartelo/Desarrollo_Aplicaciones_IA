# ------------------------------------------------------------
# Componente conversacional: clasificador de intenciones y reglas
# ------------------------------------------------------------
# Carga el modelo SVM + Bag of Words entrenado en el notebook del chatbot y la base
# de conocimiento (respuestas, datos de la tienda, entidades y palabras de molestia).

import json
import random
import re

import joblib
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer

import config
from nlp_utils import normalizar_texto, stems

nltk.download("vader_lexicon", quiet=True)

# ------------------------------------------------------------
# 1. Carga del modelo y de la base de conocimiento
# ------------------------------------------------------------

artefactos = joblib.load(config.RUTA_MODELO_TEXTO)
vectorizador = artefactos["vectorizador"]
modelo = artefactos["modelo"]

with open(config.RUTA_CONOCIMIENTO, encoding="utf-8") as archivo:
    conocimiento = json.load(archivo)

DATOS_TIENDA = conocimiento["DATOS_TIENDA"]
RESPUESTAS = conocimiento["RESPUESTAS"]
INTENCIONES_SENSIBLES = set(conocimiento["INTENCIONES_SENSIBLES"])
CATALOGO_ENTIDADES = conocimiento["catalogo_entidades"]
PALABRAS_MOLESTIA = conocimiento["PALABRAS_MOLESTIA"]
MENSAJE_FALLBACK = conocimiento["MENSAJE_FALLBACK"]

# En la aplicación web el cliente sube la foto con un botón en lugar de escribir la ruta,
# así que se ajustan las respuestas de la intención classify_image
RESPUESTAS["classify_image"] = [
    "Sure! Please upload a photo of the item with the 'Upload a photo' button and I'll tell you what it is.",
    "Of course, I can help with that. Upload a photo of the item and I'll identify it for you.",
]

analizador_sentimiento = SentimentIntensityAnalyzer()

INFO_MODELO = {
    "modelo": "SVM lineal calibrado + Bag of Words (palabras y pares de palabras)",
    "intenciones": len(modelo.classes_),
    "vocabulario": len(vectorizador.vocabulary_),
}

# Reglas de palabras clave que complementan al modelo en intenciones que comparten muchas
# palabras, como track_order y place_order, que en las frases de ropa obtuvieron el F1 más bajo.
# Cada regla tiene el patrón que la activa, las palabras que la descartan y la intención.
REGLAS_INTENCION = [
    {
        "intencion": "track_order",
        "patron": r"\bwhere\b.*\b(order|orders|package|parcel|shipment)\b"
                  r"|\btrack\w*\b.*\b(order|package|parcel|shipment)\b"
                  r"|\b(order|package|shipment) status\b"
                  r"|\bstatus of (my|the|an) (order|package|shipment)\b"
                  r"|\bhas my (order|package) (shipped|arrived)\b",
        "excluir": r"\b(place|buy|make|cancel|change|modify|refund|invoice|bill)\b",
    },
]

# ------------------------------------------------------------
# 2. Funciones del componente conversacional
# ------------------------------------------------------------

def aplicar_reglas(mensaje):
    """
    Devuelve la intención de la primera regla de palabras clave que coincide con el mensaje, o None.
    """
    texto = normalizar_texto(mensaje)
    for regla in REGLAS_INTENCION:
        if re.search(regla["patron"], texto) and not re.search(regla["excluir"], texto):
            return regla["intencion"]
    return None


def detectar_intencion(mensaje):
    """
    Devuelve la intención más probable, su probabilidad, las tres intenciones más probables
    y el origen de la decisión (modelo o regla de palabras clave).
    Si la probabilidad es menor al umbral la intención es "desconocida".
    """
    if not stems(mensaje):
        return "desconocida", 0.0, [], "modelo"

    probabilidades = modelo.predict_proba(vectorizador.transform([mensaje]))[0]
    orden = probabilidades.argsort()[::-1][:3]
    top3 = [{"intencion": modelo.classes_[i], "probabilidad": round(float(probabilidades[i]), 3)} for i in orden]

    mejor_intencion = top3[0]["intencion"]
    probabilidad = top3[0]["probabilidad"]

    # Si una regla de palabras clave coincide, se usa su intención
    intencion_regla = aplicar_reglas(mensaje)
    if intencion_regla and intencion_regla != mejor_intencion:
        return intencion_regla, 1.0, top3, "regla de palabras clave"

    if probabilidad < config.UMBRAL_INTENCION:
        return "desconocida", probabilidad, top3, "modelo"
    return mejor_intencion, probabilidad, top3, "modelo"


def detectar_entidades(mensaje):
    """
    Detecta prenda, talla, color, método de pago, tipo de envío y número de pedido.
    """
    texto = normalizar_texto(mensaje)
    entidades = {}

    for entidad, valores in CATALOGO_ENTIDADES.items():
        for valor, palabras_clave in valores.items():
            for palabra in palabras_clave:
                if re.search(rf"\b{re.escape(palabra)}\b", texto):
                    entidades[entidad] = valor
                    break
            if entidad in entidades:
                break

    pedido = re.search(r"(?:order|#)\s*#?\s*(\d{4,})", texto)
    if pedido:
        entidades["numero_pedido"] = pedido.group(1)

    return entidades


def detectar_caso_sensible(mensaje, intencion):
    """
    Indica si el mensaje debe pasar a un agente humano y el motivo.
    """
    if intencion in INTENCIONES_SENSIBLES:
        return True, "intención sensible"

    sentimiento = analizador_sentimiento.polarity_scores(mensaje)["compound"]
    if sentimiento <= config.UMBRAL_SENTIMIENTO:
        return True, f"sentimiento negativo ({sentimiento:.2f})"

    texto = normalizar_texto(mensaje)
    for palabra in PALABRAS_MOLESTIA:
        if re.search(rf"\b{re.escape(palabra)}\b", texto):
            return True, f"palabra de molestia: {palabra}"

    return False, ""


def respuesta_de_intencion(intencion, entidades=None, prenda="item"):
    """
    Elige una de las respuestas de la intención y rellena los marcadores
    con los datos de la tienda, las entidades y la prenda del contexto.
    """
    entidades = entidades or {}
    plantilla = random.choice(RESPUESTAS[intencion])
    valores = {**DATOS_TIENDA, "prenda": prenda, **entidades}
    return plantilla.format(**valores)


def analizar_texto(mensaje):
    """
    Análisis completo de un mensaje: intención, entidades y caso sensible.
    Es lo que usa el endpoint /chat y el agente.
    """
    intencion, probabilidad, top3, origen = detectar_intencion(mensaje)
    entidades = detectar_entidades(mensaje)
    sensible, motivo = detectar_caso_sensible(mensaje, intencion)
    return {
        "intencion": intencion,
        "probabilidad": probabilidad,
        "origen": origen,
        "top3": top3,
        "entidades": entidades,
        "caso_sensible": sensible,
        "motivo_sensible": motivo,
    }

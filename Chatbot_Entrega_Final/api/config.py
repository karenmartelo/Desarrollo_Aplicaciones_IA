# ------------------------------------------------------------
# Configuración de la API
# ------------------------------------------------------------
# Rutas de los modelos y umbrales de decisión en un solo lugar, para así poder
# ajustarlos sin tocar el resto del código. Algunos valores se pueden cambiar
# con variables de entorno al levantar la API.

import os

CARPETA_API = os.path.dirname(os.path.abspath(__file__))
CARPETA_MODELOS = os.path.join(CARPETA_API, "modelos")
CARPETA_LOGS = os.path.join(CARPETA_API, "logs")

# Archivos que se generan en los notebooks
RUTA_MODELO_TEXTO = os.path.join(CARPETA_MODELOS, "modelo_texto.joblib")
RUTA_CONOCIMIENTO = os.path.join(CARPETA_MODELOS, "conocimiento.json")
RUTA_MODELO_VISUAL = os.path.join(CARPETA_MODELOS, "modelo_visual.pt")

# Umbrales del componente conversacional (los mismos de los notebooks)
UMBRAL_INTENCION = 0.4          # probabilidad mínima para aceptar la intención
UMBRAL_SENTIMIENTO = -0.5       # sentimiento de VADER a partir del cual el caso es sensible

# Umbrales del componente visual
UMBRAL_IMAGEN = 0.6             # probabilidad mínima para dar la prenda como segura

# Validación de las imágenes que sube el usuario
EXTENSIONES_PERMITIDAS = {"jpg", "jpeg", "png", "webp", "avif"}   # avif es el formato que entregan Unsplash y Pexels
TAMANO_MAXIMO_MB = 5
LADO_MINIMO = 28                # píxeles; Fashion-MNIST mide 28x28
LADO_MAXIMO = 6000
BRILLO_MINIMO = 15              # promedio en escala de grises (0 a 255)
BRILLO_MAXIMO = 250
CONTRASTE_MINIMO = 8            # desviación estándar mínima; menos que esto es una imagen lisa
NITIDEZ_MINIMA = 10             # varianza del Laplaciano; menos que esto es una imagen muy borrosa

# Recorte automático de la prenda en fotos reales antes de clasificarlas (ver preparacion.py).
# En la evaluación con fotos reales la preparación original obtuvo mejor accuracy por prenda,
# por lo que el recorte queda apagado; se puede activar con la variable de entorno RECORTE_AUTOMATICO=1
RECORTE_AUTOMATICO = os.environ.get("RECORTE_AUTOMATICO", "0") == "1"

# Filtro de dominio: revisa con la EfficientNet original de ImageNet si la foto es de ropa.
# Se puede apagar con la variable de entorno FILTRO_DOMINIO=0
FILTRO_DOMINIO = os.environ.get("FILTRO_DOMINIO", "1") == "1"
UMBRAL_DOMINIO = float(os.environ.get("UMBRAL_DOMINIO", "0.20"))

# Agente: número de fallbacks seguidos antes de ofrecer un agente humano
FALLBACKS_PARA_ESCALAR = 2

# Puerto de la API
PUERTO = int(os.environ.get("PUERTO", "5000"))

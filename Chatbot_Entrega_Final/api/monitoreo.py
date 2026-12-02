# ------------------------------------------------------------
# Monitoreo de la API
# ------------------------------------------------------------
# Registra cada petición en un archivo de log (una línea JSON por evento) y lleva
# contadores en memoria: peticiones por endpoint, errores, tiempos de respuesta,
# intenciones detectadas, acciones del agente e imágenes rechazadas.

import json
import logging
import os
import time
from collections import Counter, deque
from datetime import datetime

import config

os.makedirs(config.CARPETA_LOGS, exist_ok=True)

logger = logging.getLogger("api_tienda")
logger.setLevel(logging.INFO)
if not logger.handlers:
    manejador = logging.FileHandler(os.path.join(config.CARPETA_LOGS, "api.log"), encoding="utf-8")
    manejador.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(manejador)

INICIO = time.time()
contadores = {
    "peticiones": Counter(),
    "errores": Counter(),
    "intenciones": Counter(),
    "acciones": Counter(),
    "rechazos_imagen": Counter(),
    "prendas": Counter(),
}
latencias = deque(maxlen=500)
ultimos_eventos = deque(maxlen=500)


def registrar(endpoint, codigo, latencia_ms, **datos):
    """
    Guarda el evento en el log y actualiza los contadores.
    """
    evento = {
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "endpoint": endpoint,
        "codigo": codigo,
        "latencia_ms": round(latencia_ms, 1),
        **datos,
    }
    logger.info(json.dumps(evento, ensure_ascii=False))

    contadores["peticiones"][endpoint] += 1
    if codigo >= 400:
        contadores["errores"][datos.get("error", str(codigo))] += 1
    if datos.get("intencion"):
        contadores["intenciones"][datos["intencion"]] += 1
    if datos.get("accion"):
        contadores["acciones"][datos["accion"]] += 1
    if datos.get("rechazo"):
        contadores["rechazos_imagen"][datos["rechazo"]] += 1
    if datos.get("prenda"):
        contadores["prendas"][datos["prenda"]] += 1

    latencias.append(latencia_ms)
    ultimos_eventos.appendleft(evento)


def resumen():
    """
    Resumen de las métricas de operación para el endpoint /metricas.
    """
    valores = sorted(latencias)
    total = sum(contadores["peticiones"].values())
    errores = sum(contadores["errores"].values())
    return {
        "tiempo_activo_min": round((time.time() - INICIO) / 60, 1),
        "peticiones_totales": total,
        "errores_totales": errores,
        "tasa_error": round(errores / total, 4) if total else 0,
        "latencia_promedio_ms": round(sum(valores) / len(valores), 1) if valores else 0,
        "latencia_p95_ms": round(valores[int(0.95 * (len(valores) - 1))], 1) if valores else 0,
        "peticiones_por_endpoint": dict(contadores["peticiones"]),
        "errores_por_tipo": dict(contadores["errores"]),
        "intenciones": dict(contadores["intenciones"].most_common()),
        "acciones_agente": dict(contadores["acciones"].most_common()),
        "rechazos_imagen": dict(contadores["rechazos_imagen"]),
        "prendas_detectadas": dict(contadores["prendas"].most_common()),
        "ultimos_eventos": list(ultimos_eventos),
    }

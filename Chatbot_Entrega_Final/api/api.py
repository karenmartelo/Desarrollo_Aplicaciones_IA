# ------------------------------------------------------------
# API REST de la tienda de ropa (Flask)
# ------------------------------------------------------------
# Expone los servicios de inferencia que usa la aplicación de Streamlit:
#   GET  /            información general de la API
#   GET  /health      estado de la API y de los modelos
#   POST /chat        clasificador de intenciones (componente conversacional)
#   POST /predict-image  validación y clasificación de una imagen (componente visual)
#   POST /agente      agente híbrido que coordina ambos componentes en cada turno
#   GET  /metricas    métricas de operación para el monitoreo
#
# Para levantarla:  python api.py

import json
import time
import traceback

from flask import Flask, jsonify, request

import config
import monitoreo

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = (config.TAMANO_MAXIMO_MB + 1) * 1024 * 1024
app.json.ensure_ascii = False

# ------------------------------------------------------------
# 1. Carga de los modelos (una sola vez, al arrancar la API)
# ------------------------------------------------------------

print("Cargando modelos...")
inicio_carga = time.time()
import clasificador_texto
import clasificador_visual
import agente
from validacion import validar_imagen
TIEMPO_CARGA = round(time.time() - inicio_carga, 1)
print(f"Modelos cargados en {TIEMPO_CARGA} s | dispositivo: {clasificador_visual.DISPOSITIVO}")


def responder_error(endpoint, codigo, error, mensaje, inicio, **datos):
    """
    Devuelve un error en formato JSON y lo registra en el monitoreo.
    """
    latencia = (time.time() - inicio) * 1000
    monitoreo.registrar(endpoint, codigo, latencia, error=error, **datos)
    return jsonify({"error": error, "mensaje": mensaje}), codigo

# ------------------------------------------------------------
# 2. Endpoints de información y salud
# ------------------------------------------------------------

@app.route("/", methods=["GET"])
def inicio():
    return jsonify({
        "mensaje": "API de la tienda de ropa activa",
        "endpoints": ["/health", "/chat", "/predict-image", "/agente", "/metricas"],
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "estado": "ok",
        "tiempo_carga_modelos_s": TIEMPO_CARGA,
        "modelo_texto": clasificador_texto.INFO_MODELO,
        "modelo_visual": clasificador_visual.INFO_MODELO,
        "umbrales": {
            "intencion": config.UMBRAL_INTENCION,
            "imagen": config.UMBRAL_IMAGEN,
            "sentimiento": config.UMBRAL_SENTIMIENTO,
            "dominio": config.UMBRAL_DOMINIO,
        },
        "tiempo_activo_min": monitoreo.resumen()["tiempo_activo_min"],
    })


@app.route("/metricas", methods=["GET"])
def metricas():
    return jsonify(monitoreo.resumen())

# ------------------------------------------------------------
# 3. Componente conversacional
# ------------------------------------------------------------

@app.route("/chat", methods=["POST"])
def chat():
    inicio = time.time()
    datos = request.get_json(silent=True)
    if not datos or not str(datos.get("mensaje", "")).strip():
        return responder_error("/chat", 400, "mensaje_vacio", "Debe enviarse el campo 'mensaje' con texto.", inicio)

    try:
        analisis = clasificador_texto.analizar_texto(datos["mensaje"])
        intencion = analisis["intencion"]
        if analisis["caso_sensible"]:
            accion = "canalizar_agente"
        elif intencion == "desconocida":
            accion = "fallback"
        else:
            accion = "respuesta_automatica"
        if intencion == "desconocida":
            texto_respuesta = clasificador_texto.MENSAJE_FALLBACK
        else:
            texto_respuesta = clasificador_texto.respuesta_de_intencion(intencion, analisis["entidades"])
        analisis.update({"accion": accion, "respuesta": texto_respuesta})
    except Exception as error:
        traceback.print_exc()
        return responder_error("/chat", 500, "error_interno", "Ocurrió un error al procesar el mensaje.", inicio,
                               detalle=str(error))

    latencia = (time.time() - inicio) * 1000
    monitoreo.registrar("/chat", 200, latencia, intencion=intencion, accion=accion)
    analisis["latencia_ms"] = round(latencia, 1)
    return jsonify(analisis)

# ------------------------------------------------------------
# 4. Componente visual
# ------------------------------------------------------------

@app.route("/predict-image", methods=["POST"])
def predict_image():
    inicio = time.time()
    if "file" not in request.files or request.files["file"].filename == "":
        return responder_error("/predict-image", 400, "sin_archivo", "No se recibió ninguna imagen.", inicio)

    archivo = request.files["file"]
    validacion = validar_imagen(archivo.read(), archivo.filename)
    if not validacion["valida"]:
        return responder_error("/predict-image", validacion["codigo"], validacion["motivo"], validacion["mensaje"],
                               inicio, rechazo=validacion["motivo"])

    try:
        dominio = clasificador_visual.revisar_dominio(validacion["imagen"])
        if not dominio["es_prenda"]:
            return responder_error("/predict-image", 422, "fuera_de_dominio",
                                   "La imagen no parece ser una prenda de ropa.", inicio, rechazo="fuera_de_dominio")
        prediccion = clasificador_visual.clasificar_prenda(validacion["imagen"])
    except Exception as error:
        traceback.print_exc()
        return responder_error("/predict-image", 500, "error_interno", "Ocurrió un error al clasificar la imagen.",
                               inicio, detalle=str(error))

    prediccion["confiable"] = prediccion["probabilidad"] >= config.UMBRAL_IMAGEN
    prediccion["validacion"] = validacion["detalle"]
    prediccion["dominio"] = dominio
    latencia = (time.time() - inicio) * 1000
    monitoreo.registrar("/predict-image", 200, latencia, prenda=prediccion["prenda"],
                        clase=prediccion["clase"], probabilidad=prediccion["probabilidad"])
    prediccion["latencia_ms"] = round(latencia, 1)
    return jsonify(prediccion)

# ------------------------------------------------------------
# 5. Agente inteligente
# ------------------------------------------------------------

@app.route("/agente", methods=["POST"])
def endpoint_agente():
    """
    Recibe el mensaje, el estado de la conversación y, opcionalmente, una imagen.
    Acepta formulario (multipart/form-data, con o sin imagen) o JSON (solo texto).
    """
    inicio = time.time()
    if request.files or request.form:
        mensaje = request.form.get("mensaje", "")
        estado_texto = request.form.get("estado", "{}")
    else:
        datos = request.get_json(silent=True) or {}
        mensaje = datos.get("mensaje", "")
        estado_texto = datos.get("estado", {})

    try:
        estado = json.loads(estado_texto) if isinstance(estado_texto, str) else (estado_texto or {})
    except json.JSONDecodeError:
        return responder_error("/agente", 400, "estado_invalido", "El estado de la conversación no es un JSON válido.",
                               inicio)

    imagen = None
    if "file" in request.files and request.files["file"].filename:
        archivo = request.files["file"]
        imagen = (archivo.read(), archivo.filename)

    try:
        resultado = agente.atender(mensaje, imagen, estado)
    except Exception as error:
        traceback.print_exc()
        return responder_error("/agente", 500, "error_interno", "El agente no pudo procesar el mensaje.", inicio,
                               detalle=str(error))

    latencia = (time.time() - inicio) * 1000
    imagen_resultado = resultado.get("imagen") or {}
    monitoreo.registrar("/agente", 200, latencia, intencion=resultado.get("intencion"), accion=resultado["accion"],
                        prenda=imagen_resultado.get("prenda"),
                        rechazo=resultado["motivo"] if resultado["accion"] == "rechazar_imagen" else None)
    resultado["latencia_ms"] = round(latencia, 1)
    return jsonify(resultado)

# ------------------------------------------------------------
# 6. Manejo de errores generales
# ------------------------------------------------------------

@app.errorhandler(413)
def archivo_muy_grande(error):
    monitoreo.registrar(request.path, 413, 0, error="archivo_muy_grande")
    return jsonify({"error": "archivo_muy_grande",
                    "mensaje": f"La imagen supera el tamaño máximo de {config.TAMANO_MAXIMO_MB} MB."}), 413


@app.errorhandler(404)
def no_encontrado(error):
    return jsonify({"error": "no_encontrado", "mensaje": f"La ruta {request.path} no existe."}), 404


@app.errorhandler(405)
def metodo_no_permitido(error):
    return jsonify({"error": "metodo_no_permitido", "mensaje": f"El método {request.method} no está permitido."}), 405


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=config.PUERTO, threaded=True)

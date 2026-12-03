# ------------------------------------------------------------
# Aplicación web de la tienda de ropa (Streamlit)
# ------------------------------------------------------------
# Interfaz del asistente multimodal. No tiene modelos: envía cada mensaje o foto a la
# API de Flask (endpoint /agente) y muestra la respuesta del agente. El estado de la
# conversación se guarda aquí, en st.session_state, y viaja con cada petición.
#
# Pestañas:
#   Shopping assistant: chat con el cliente (en inglés, como la tienda)
#   Métricas de los modelos: resultados de evaluación del chatbot y del clasificador visual
#   Monitoreo: métricas de operación de la API y errores
#   Arquitectura y uso responsable: cómo funciona el sistema y sus consideraciones éticas

import io
import json
import os
import time
from datetime import datetime

import pandas as pd
import requests
import streamlit as st
from PIL import Image

CARPETA_APP = os.path.dirname(os.path.abspath(__file__))
CARPETA_ASSETS = os.path.join(CARPETA_APP, "assets")
TIEMPO_ESPERA = 60                # segundos máximos de espera de la API
TAMANO_MAXIMO_MB = 5
EXTENSIONES = ["jpg", "jpeg", "png", "webp", "avif"]

st.set_page_config(page_title="Online Clothing Store | Virtual Assistant", page_icon="🛍️", layout="wide")

# ------------------------------------------------------------
# 1. Estado de la sesión
# ------------------------------------------------------------

def url_inicial():
    """
    La URL de la API se toma de los secrets de Streamlit Cloud, de una variable de entorno
    o, si no hay ninguna, de la API local.
    """
    try:
        return st.secrets["API_URL"]
    except Exception:
        return os.environ.get("API_URL", "http://localhost:5000")


SALUDO = ("Hi there! I'm the virtual assistant for our online clothing store. I can help you with your orders, "
          "shipping, exchanges, returns and refunds, payments or your account. I can also identify a clothing item "
          "from a photo, just upload it below.")

if "api_url" not in st.session_state:
    st.session_state.api_url = url_inicial().rstrip("/")
if "mensajes" not in st.session_state:
    st.session_state.mensajes = [{"rol": "assistant", "texto": SALUDO}]
if "estado_agente" not in st.session_state:
    st.session_state.estado_agente = {}
if "errores_cliente" not in st.session_state:
    st.session_state.errores_cliente = []
if "id_uploader" not in st.session_state:
    st.session_state.id_uploader = 0


def registrar_error_cliente(tipo, detalle):
    st.session_state.errores_cliente.insert(0, {
        "fecha": datetime.now().strftime("%H:%M:%S"), "tipo": tipo, "detalle": str(detalle)[:200]})

# ------------------------------------------------------------
# 2. Comunicación con la API
# ------------------------------------------------------------

def llamar_api(metodo, ruta, **kwargs):
    """
    Llama a la API y devuelve (datos, mensaje_de_error). Maneja los errores de conexión,
    de tiempo de espera y las respuestas con código de error.
    """
    url = f"{st.session_state.api_url}{ruta}"
    try:
        respuesta = requests.request(metodo, url, timeout=TIEMPO_ESPERA, **kwargs)
    except requests.exceptions.ConnectionError as error:
        registrar_error_cliente("sin_conexion", error)
        return None, "I can't reach the assistant service right now. Please try again in a moment."
    except requests.exceptions.Timeout as error:
        registrar_error_cliente("tiempo_agotado", error)
        return None, "The assistant is taking too long to answer. Please try again."

    try:
        datos = respuesta.json()
    except ValueError:
        registrar_error_cliente("respuesta_no_json", respuesta.text)
        return None, "The assistant service sent an unexpected answer. Please try again."

    if respuesta.status_code >= 400:
        registrar_error_cliente(datos.get("error", respuesta.status_code), datos.get("mensaje", ""))
        return datos, datos.get("mensaje", "Something went wrong, please try again.")
    return datos, None


def vista_previa(contenido):
    """
    Convierte la foto a PNG para mostrarla, ya que el navegador no siempre muestra AVIF o WEBP.
    """
    try:
        imagen = Image.open(io.BytesIO(contenido))
        imagen.thumbnail((600, 600))
        salida = io.BytesIO()
        imagen.convert("RGB").save(salida, format="PNG")
        return salida.getvalue()
    except Exception:
        return contenido


def enviar_al_agente(mensaje="", archivo=None):
    """
    Envía el turno al agente, guarda la respuesta en el historial y actualiza el estado.
    """
    entrada = {"rol": "user", "texto": mensaje}
    if archivo is not None:
        entrada["imagen"] = vista_previa(archivo.getvalue())
    st.session_state.mensajes.append(entrada)

    datos_formulario = {"mensaje": mensaje, "estado": json.dumps(st.session_state.estado_agente)}
    archivos = None
    if archivo is not None:
        archivos = {"file": (archivo.name, archivo.getvalue(), archivo.type)}

    with st.spinner("The assistant is thinking..."):
        datos, error = llamar_api("POST", "/agente", data=datos_formulario, files=archivos)

    if error:
        st.session_state.mensajes.append({"rol": "assistant", "texto": error, "es_error": True})
        return

    st.session_state.estado_agente = datos.get("estado", {})
    st.session_state.mensajes.append({"rol": "assistant", "texto": datos["respuesta"], "detalle": datos})

# ------------------------------------------------------------
# 3. Barra lateral: conexión y conversación
# ------------------------------------------------------------

with st.sidebar:
    st.header("⚙️ Conexión con la API")
    nueva_url = st.text_input("URL de la API (Flask)", value=st.session_state.api_url,
                              help="URL pública de Cloudflare Tunnel o http://localhost:5000")
    st.session_state.api_url = nueva_url.strip().rstrip("/")

    if st.button("Probar conexión"):
        inicio = time.time()
        salud, error = llamar_api("GET", "/health")
        if error:
            st.error(f"Sin conexión: {error}")
        else:
            st.success(f"API activa ({(time.time() - inicio) * 1000:.0f} ms)")
            st.caption(f"Texto: {salud['modelo_texto']['modelo']}")
            st.caption(f"Imagen: {salud['modelo_visual']['modelo']} | {salud['modelo_visual']['dispositivo']}")

    st.divider()
    if st.button("🔄 Nueva conversación"):
        st.session_state.mensajes = [{"rol": "assistant", "texto": SALUDO}]
        st.session_state.estado_agente = {}
        st.session_state.id_uploader += 1
        st.rerun()

    with st.expander("Estado del agente"):
        st.json(st.session_state.estado_agente or {"info": "Conversación nueva"})

    st.caption("🔒 Las fotos se procesan en memoria para clasificarlas y no se guardan en el servidor.")

# ------------------------------------------------------------
# 4. Pestañas
# ------------------------------------------------------------

st.title("🛍️ Online Clothing Store")
tab_chat, tab_metricas, tab_monitoreo, tab_info = st.tabs(
    ["💬 Shopping assistant", "📊 Métricas de los modelos", "🩺 Monitoreo", "🤖 Arquitectura y uso responsable"])

# ------------------------------------------------------------
# 4.1 Chat con el cliente
# ------------------------------------------------------------

ICONOS_ACCION = {
    "respuesta_automatica": "✅", "imagen_y_texto": "✅", "clasificar_imagen": "👕", "completar_objetivo": "🎯",
    "clasificar_imagen_baja_confianza": "🤔", "solicitar_imagen": "📷", "solicitar_imagen_para_objetivo": "📷",
    "rechazar_imagen": "⚠️", "fallback": "❓", "fallback_ofrecer_agente": "🙋", "canalizar_agente": "🙋",
}

with tab_chat:
    st.caption("You're chatting with a virtual assistant. Complaints and payment issues are always passed to a "
               "member of our team.")

    columna_chat, columna_foto = st.columns([2, 1])

    with columna_chat:
        contenedor = st.container(height=520)
        with contenedor:
            for mensaje in st.session_state.mensajes:
                with st.chat_message(mensaje["rol"]):
                    if mensaje.get("imagen"):
                        st.image(mensaje["imagen"], width=160)
                    if mensaje.get("texto"):
                        if mensaje.get("es_error"):
                            st.warning(mensaje["texto"])
                        else:
                            st.write(mensaje["texto"])

                    detalle = mensaje.get("detalle")
                    if detalle:
                        accion = detalle.get("accion", "")
                        with st.expander(f"{ICONOS_ACCION.get(accion, '🔍')} Cómo decidió el agente: {accion}"):
                            columnas = st.columns(3)
                            if detalle.get("intencion"):
                                columnas[0].metric("Intención", detalle["intencion"],
                                                   f"{detalle['probabilidad']:.0%}" if detalle.get("probabilidad") else None,
                                                   delta_color="off")
                            if detalle.get("imagen"):
                                columnas[1].metric("Prenda", detalle["imagen"]["clase"],
                                                   f"{detalle['imagen']['probabilidad']:.0%}", delta_color="off")
                            columnas[2].metric("Tiempo de respuesta", f"{detalle.get('latencia_ms', 0):.0f} ms")
                            if detalle.get("entidades"):
                                st.caption(f"Entidades: {detalle['entidades']}")
                            st.dataframe(pd.DataFrame(detalle.get("traza", [])), hide_index=True)

        st.write("Try one of these:")
        sugerencias = st.columns(4)
        ejemplos = ["Where is my order?", "I want to exchange an item", "What's your refund policy?",
                    "Can you identify a photo?"]
        for columna, ejemplo in zip(sugerencias, ejemplos):
            if columna.button(ejemplo):
                enviar_al_agente(ejemplo)
                st.rerun()

    with columna_foto:
        st.subheader("📷 Upload a photo")
        archivo = st.file_uploader("Photo of the clothing item (JPG, PNG, WEBP or AVIF, up to 5 MB)", type=EXTENSIONES,
                                   key=f"foto_{st.session_state.id_uploader}")
        if archivo is not None:
            tamano_mb = archivo.size / (1024 * 1024)
            if tamano_mb > TAMANO_MAXIMO_MB:
                st.error(f"The photo is too large ({tamano_mb:.1f} MB). The maximum size is {TAMANO_MAXIMO_MB} MB.")
            else:
                st.image(vista_previa(archivo.getvalue()), width=220)
                comentario = st.text_input("Add a message (optional)", placeholder="Can I exchange this?")
                if st.button("Send photo", type="primary"):
                    enviar_al_agente(comentario, archivo)
                    st.session_state.id_uploader += 1
                    st.rerun()

    texto = st.chat_input("Type your message...")
    if texto:
        enviar_al_agente(texto)
        st.rerun()

# ------------------------------------------------------------
# 4.2 Métricas de evaluación de los modelos
# ------------------------------------------------------------

with tab_metricas:
    st.header("Métricas de evaluación")
    st.caption("Resultados obtenidos en los notebooks de entrenamiento con los conjuntos de prueba, que los modelos no "
               "vieron durante el entrenamiento.")

    with open(os.path.join(CARPETA_ASSETS, "metricas.json"), encoding="utf-8") as archivo_metricas:
        metricas = json.load(archivo_metricas)

    st.subheader("Clasificador de intenciones (SVM + Bag of Words)")
    columnas = st.columns(4)
    resumen_texto = metricas["texto"]["resumen"]
    for columna, (nombre, valor) in zip(columnas, resumen_texto.items()):
        columna.metric(nombre, f"{valor:.2f} %")
    st.dataframe(pd.DataFrame(metricas["texto"]["por_conjunto"]), hide_index=True)

    st.subheader("Chatbot completo (modelo + umbral + regla de casos sensibles)")
    st.dataframe(pd.DataFrame(metricas["chatbot"]).astype(str), hide_index=True)

    st.subheader("Clasificador visual (EfficientNet-B0 con transferencia de aprendizaje)")
    columnas = st.columns(4)
    for columna, (nombre, valor) in zip(columnas, metricas["visual"]["resumen"].items()):
        columna.metric(nombre, f"{valor:.2f} %")
    st.dataframe(pd.DataFrame(metricas["visual"]["por_conjunto"]), hide_index=True)
    st.dataframe(pd.DataFrame(metricas["visual"]["por_clase"]), hide_index=True)

    columna_1, columna_2 = st.columns(2)
    with columna_1:
        st.image(os.path.join(CARPETA_ASSETS, "matriz_confusion_visual.png"),
                 caption="Matriz de confusión del clasificador visual")
    with columna_2:
        st.image(os.path.join(CARPETA_ASSETS, "curvas_roc_visual.png"), caption="Curvas ROC por clase")
    with st.expander("Matriz de confusión del clasificador de intenciones"):
        st.image(os.path.join(CARPETA_ASSETS, "matriz_confusion_texto.png"))

    # Prueba con fotos reales (se genera con pruebas/evaluar_fotos_reales.py)
    st.subheader("Clasificador visual con fotos reales")
    ruta_fotos_reales = os.path.join(CARPETA_ASSETS, "metricas_fotos_reales.json")
    if os.path.isfile(ruta_fotos_reales):
        with open(ruta_fotos_reales, encoding="utf-8") as archivo_fotos:
            fotos_reales = json.load(archivo_fotos)
        st.caption(f"Fotos reales de bancos gratuitos (Unsplash y Pexels): {fotos_reales['fotos_validas']} fotos "
                   "evaluadas. Se compara la preparación original con la preparación que recorta la prenda.")
        st.dataframe(pd.DataFrame(fotos_reales["comparacion"]), hide_index=True)
        st.dataframe(pd.DataFrame(fotos_reales["por_prenda"]), hide_index=True)
        columna_1, columna_2 = st.columns(2)
        with columna_1:
            st.image(os.path.join(CARPETA_ASSETS, "fotos_reales_matriz.png"))
        with columna_2:
            with st.expander("Ejemplos de fotos reales"):
                st.image(os.path.join(CARPETA_ASSETS, "fotos_reales_ejemplos.png"))
    else:
        st.info("El modelo se entrenó con imágenes tipo Fashion-MNIST (28x28, escala de grises y fondo negro). "
                "La evaluación con fotos reales se agrega al correr pruebas/evaluar_fotos_reales.py.")

# ------------------------------------------------------------
# 4.3 Monitoreo de la API
# ------------------------------------------------------------

with tab_monitoreo:
    st.header("Monitoreo de la aplicación")
    if st.button("🔄 Actualizar métricas"):
        st.rerun()

    datos, error = llamar_api("GET", "/metricas")
    if error:
        st.error(f"No fue posible obtener las métricas de la API: {error}")
    else:
        columnas = st.columns(5)
        columnas[0].metric("Peticiones", datos["peticiones_totales"])
        columnas[1].metric("Tasa de error", f"{datos['tasa_error']:.1%}")
        columnas[2].metric("Latencia promedio", f"{datos['latencia_promedio_ms']:.0f} ms")
        columnas[3].metric("Latencia p95", f"{datos['latencia_p95_ms']:.0f} ms")
        columnas[4].metric("Tiempo activo", f"{datos['tiempo_activo_min']:.0f} min")

        graficas = [("Acciones del agente", "acciones_agente"), ("Intenciones detectadas", "intenciones"),
                    ("Prendas detectadas", "prendas_detectadas"), ("Imágenes rechazadas por motivo", "rechazos_imagen")]
        columnas = st.columns(2)
        for posicion, (titulo, clave) in enumerate(graficas):
            with columnas[posicion % 2]:
                st.markdown(f"**{titulo}**")
                if datos[clave]:
                    st.bar_chart(pd.Series(datos[clave], name="cantidad"), horizontal=True)
                else:
                    st.caption("Sin datos todavía")

        st.markdown("**Errores registrados por la API**")
        if datos["errores_por_tipo"]:
            st.dataframe(pd.Series(datos["errores_por_tipo"], name="cantidad"))
        else:
            st.caption("Sin errores")

        st.markdown("**Eventos registrados**")
        if datos["ultimos_eventos"]:
            eventos = pd.DataFrame(datos["ultimos_eventos"])
            st.dataframe(eventos, hide_index=True)
            # Los eventos se pueden descargar como evidencia de las pruebas funcionales
            st.download_button("⬇️ Descargar eventos (CSV)", eventos.to_csv(index=False).encode("utf-8-sig"),
                               file_name="eventos_aplicacion.csv", mime="text/csv")

    st.markdown("**Errores de conexión detectados por la aplicación**")
    if st.session_state.errores_cliente:
        st.dataframe(pd.DataFrame(st.session_state.errores_cliente), hide_index=True)
    else:
        st.caption("Sin errores de conexión en esta sesión")

# ------------------------------------------------------------
# 4.4 Arquitectura y uso responsable
# ------------------------------------------------------------

with tab_info:
    st.header("Cómo funciona el asistente")
    st.image(os.path.join(CARPETA_ASSETS, "arquitectura.png"))
    st.markdown("""
La aplicación de Streamlit es la interfaz del cliente y no contiene modelos. Cada mensaje o foto se envía a la
API REST de Flask, donde un **agente híbrido** decide en cada turno qué componente debe responder:

- **Capa reactiva:** reglas de prioridad que actúan de inmediato, como canalizar a una persona los casos
  sensibles o rechazar una imagen que no se puede usar.
- **Capa deliberativa:** usa el estado de la conversación para planear el siguiente paso, por ejemplo pedir una
  foto antes de resolver un cambio, completar ese cambio cuando llega la foto u ofrecer un agente humano cuando el
  cliente no ha sido entendido dos veces seguidas.

El componente conversacional usa NLTK y un clasificador SVM con Bag of Words para reconocer 29 intenciones,
complementado con reglas de palabras clave para intenciones que comparten muchas palabras, como el rastreo de un
pedido, y el componente visual usa EfficientNet-B0 con transferencia de aprendizaje para reconocer 10 tipos de prendas.
""")

    st.header("Uso responsable")
    st.markdown("""
- El cliente sabe en todo momento que está hablando con un asistente virtual, y las quejas, problemas de pago y
  solicitudes para hablar con una persona siempre se canalizan a un agente humano.
- Las fotos se procesan en memoria y no se almacenan, y se recomienda no subir fotos donde aparezcan personas,
  rostros o información personal.
- Las respuestas salen de plantillas revisadas con las políticas de la tienda, por lo que el asistente no inventa
  información sobre precios, plazos o reembolsos.
- El clasificador visual se entrenó con Fashion-MNIST, que tiene imágenes de 28x28 en escala de grises, por lo que
  puede equivocarse con fotos reales, sobre todo entre camisas, playeras y abrigos; cuando no está seguro lo dice y
  pide otra foto.
- El sistema registra métricas de operación sin guardar el contenido de las fotos.
""")

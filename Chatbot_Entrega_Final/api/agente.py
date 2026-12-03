# ------------------------------------------------------------
# Agente inteligente híbrido
# ------------------------------------------------------------
# El agente coordina el chatbot y el clasificador visual en cada turno de la conversación.
# Es híbrido porque combina dos capas:
#   Capa reactiva: reglas de prioridad que responden de inmediato a situaciones críticas,
#   como un caso sensible o una imagen que no se puede usar.
#   Capa deliberativa: usa el estado de la conversación (prenda identificada, objetivo
#   pendiente, fallbacks seguidos) para decidir el siguiente paso, por ejemplo pedir una
#   foto antes de responder un cambio o escalar a un agente humano.
#
# El ciclo de cada turno es percibir -> decidir (reactiva y deliberativa) -> actuar,
# y cada paso queda registrado en una traza para explicar cómo decidió el agente.
#
# La API no guarda la conversación: el estado viaja con cada petición, de forma que
# cualquier instancia de la API puede atender cualquier turno.

import config
from clasificador_texto import analizar_texto, respuesta_de_intencion, MENSAJE_FALLBACK, INTENCIONES_SENSIBLES
from clasificador_visual import clasificar_prenda, revisar_dominio
from validacion import validar_imagen

ESTADO_INICIAL = {
    "prenda": None,               # última prenda identificada en una imagen
    "clase": None,                # clase de Fashion-MNIST de esa imagen
    "esperando_imagen": False,    # el agente le pidió una foto al cliente
    "objetivo_pendiente": None,   # intención que se completará cuando llegue la foto
    "fallbacks_seguidos": 0,      # mensajes seguidos que no se entendieron
    "turno": 0,
}

# Intenciones para las que el agente necesita saber de qué prenda se trata
INTENCIONES_QUE_NECESITAN_PRENDA = {"exchange_item"}


def con_articulo(nombre):
    """
    Agrega el artículo en inglés: "an" antes de vocal y "a" en otro caso.
    """
    if nombre[0] in "aeiou":
        return f"an {nombre}"
    return f"a {nombre}"


def atender(mensaje="", imagen=None, estado=None):
    """
    Atiende un turno de la conversación.
    mensaje: texto del cliente (puede venir vacío si solo sube una foto)
    imagen: tupla (contenido en bytes, nombre del archivo) o None
    estado: estado de la conversación que devolvió el turno anterior
    """
    estado = {**ESTADO_INICIAL, **(estado or {})}
    estado["turno"] += 1
    mensaje = (mensaje or "").strip()
    traza = []
    respuesta = []
    resultado = {"intencion": None, "probabilidad": None, "top3_intenciones": [], "entidades": {},
                 "imagen": None, "caso_sensible": False, "motivo": "", "componentes": []}

    def paso(capa, accion, detalle=""):
        traza.append({"capa": capa, "accion": accion, "detalle": detalle})

    def terminar(accion):
        resultado.update({"respuesta": " ".join(respuesta), "accion": accion, "estado": estado, "traza": traza})
        return resultado

    # ------------------------------------------------------------
    # 1. Percepción: el agente analiza lo que recibió
    # ------------------------------------------------------------
    texto = None
    if mensaje:
        texto = analizar_texto(mensaje)
        resultado["componentes"].append("chatbot")
        resultado.update({"intencion": texto["intencion"], "probabilidad": texto["probabilidad"],
                          "top3_intenciones": texto["top3"], "entidades": texto["entidades"]})
        paso("percepción", "Clasifica la intención del texto",
             f"{texto['intencion']} ({texto['origen']}, probabilidad {texto['probabilidad']}), "
             f"entidades: {texto['entidades'] or 'ninguna'}")

    validacion = None
    dominio = None
    vision = None
    if imagen is not None:
        contenido, nombre_archivo = imagen
        validacion = validar_imagen(contenido, nombre_archivo)
        resultado["componentes"].append("validación de imagen")
        if validacion["valida"]:
            paso("percepción", "Valida la imagen", f"imagen válida {validacion['detalle']}")
            dominio = revisar_dominio(validacion["imagen"])
            if dominio["revisado"]:
                paso("percepción", "Revisa que la foto sea una prenda",
                     f"probabilidad de ropa {dominio['probabilidad_ropa']}, categoría ImageNet: {dominio['categoria_imagenet']}")
            if dominio["es_prenda"]:
                vision = clasificar_prenda(validacion["imagen"])
                resultado["componentes"].append("clasificador visual")
                resultado["imagen"] = vision
                paso("percepción", "Clasifica la prenda", f"{vision['clase']} ({vision['probabilidad']:.0%}), categoría {vision['prenda']}")
        else:
            paso("percepción", "Valida la imagen", f"imagen rechazada: {validacion['motivo']}")

    if texto is None and imagen is None:
        respuesta.append("Please type a message or upload a photo of the item.")
        paso("reactiva", "Pide un mensaje", "el turno llegó vacío")
        return terminar("solicitar_mensaje")

    # ------------------------------------------------------------
    # 2. Capa reactiva: reglas de prioridad
    # ------------------------------------------------------------

    # R1. Un caso sensible siempre pasa a un agente humano, sin importar lo demás
    if texto and texto["caso_sensible"]:
        # Si la intención no es sensible se usa la respuesta de queja para avisar que pasa a un agente
        if texto["intencion"] in INTENCIONES_SENSIBLES:
            intencion_respuesta = texto["intencion"]
        else:
            intencion_respuesta = "complaint"
        respuesta.append(respuesta_de_intencion(intencion_respuesta, texto["entidades"]))
        resultado.update({"caso_sensible": True, "motivo": texto["motivo_sensible"]})
        estado.update({"esperando_imagen": False, "objetivo_pendiente": None, "fallbacks_seguidos": 0})
        paso("reactiva", "Canaliza a un agente humano", texto["motivo_sensible"])
        return terminar("canalizar_agente")

    # R2. Una imagen que no pasa la validación no se clasifica y se pide otra
    if validacion is not None and not validacion["valida"]:
        respuesta.append(validacion["mensaje"])
        resultado["motivo"] = validacion["motivo"]
        estado["esperando_imagen"] = True
        paso("reactiva", "Rechaza la imagen y pide otra", validacion["motivo"])
        return terminar("rechazar_imagen")

    # R3. Una foto que no parece prenda no se clasifica
    if dominio is not None and not dominio["es_prenda"]:
        respuesta.append("This photo doesn't seem to show a clothing item. Could you upload a photo of the item "
                         "on a plain background?")
        resultado["motivo"] = "fuera_de_dominio"
        estado["esperando_imagen"] = True
        paso("reactiva", "Rechaza la foto por estar fuera del dominio", dominio.get("categoria_imagenet", ""))
        return terminar("rechazar_imagen")

    # ------------------------------------------------------------
    # 3. Capa deliberativa: decide el siguiente paso usando el estado
    # ------------------------------------------------------------
    accion = None
    prenda_confiable = None

    # D1. Resultado del clasificador visual
    if vision is not None:
        nombre = con_articulo(vision["nombre"])
        if vision["probabilidad"] >= config.UMBRAL_IMAGEN:
            prenda_confiable = vision["prenda"]
            estado.update({"prenda": vision["prenda"], "clase": vision["clase"], "esperando_imagen": False})
            accion = "clasificar_imagen"
            if estado["objetivo_pendiente"]:
                respuesta.append(f"Thanks! It looks like {nombre} ({vision['probabilidad']:.0%} sure), from our "
                                 f"{vision['prenda']} category.")
            else:
                respuesta.append(f"It looks like {nombre} ({vision['probabilidad']:.0%} sure), from our "
                                 f"{vision['prenda']} category. Would you like to buy it, exchange it or return it?")
            paso("deliberativa", "Comunica la prenda y la guarda en el contexto", f"prenda = {vision['prenda']}")
        else:
            estado["esperando_imagen"] = True
            accion = "clasificar_imagen_baja_confianza"
            respuesta.append(f"I'm not completely sure what this item is, my best guess is {nombre} "
                             f"({vision['probabilidad']:.0%}). Could you send a clearer photo of the item on a plain background?")
            paso("deliberativa", "Confianza baja: pide una foto más clara",
                 f"{vision['probabilidad']:.0%} es menor al umbral de {config.UMBRAL_IMAGEN:.0%}")

        # D2. Si había un objetivo esperando la foto, ahora se completa
        objetivo = estado["objetivo_pendiente"]
        intencion_texto = texto["intencion"] if texto else None
        if objetivo and prenda_confiable and intencion_texto in (None, "desconocida", "classify_image", objetivo):
            respuesta.append(respuesta_de_intencion(objetivo, prenda=prenda_confiable))
            estado["objetivo_pendiente"] = None
            accion = "completar_objetivo"
            paso("deliberativa", "Completa el objetivo pendiente con la prenda de la foto", objetivo)
            return terminar(accion)

    # D3. Decisión sobre el texto
    if texto is not None:
        intencion = texto["intencion"]
        prenda = texto["entidades"].get("prenda") or prenda_confiable or estado["prenda"]

        if intencion == "desconocida":
            if vision is not None:
                paso("deliberativa", "Texto sin intención clara: se responde solo con la imagen")
            else:
                estado["fallbacks_seguidos"] += 1
                respuesta.append(MENSAJE_FALLBACK)
                accion = "fallback"
                if estado["fallbacks_seguidos"] >= config.FALLBACKS_PARA_ESCALAR:
                    respuesta.append("If you prefer, I can connect you with one of our agents, just ask for a person.")
                    accion = "fallback_ofrecer_agente"
                    paso("deliberativa", "Ofrece un agente humano",
                         f"{estado['fallbacks_seguidos']} mensajes seguidos sin entenderse")
                else:
                    paso("deliberativa", "Pide al cliente reformular", "probabilidad menor al umbral")

        elif intencion == "classify_image":
            estado["fallbacks_seguidos"] = 0
            if vision is None:
                respuesta.append(respuesta_de_intencion("classify_image"))
                estado["esperando_imagen"] = True
                accion = "solicitar_imagen"
                paso("deliberativa", "Pide la foto de la prenda")

        elif intencion in INTENCIONES_QUE_NECESITAN_PRENDA and not prenda:
            # Plan de dos pasos: primero identificar la prenda con una foto y después resolver
            estado["fallbacks_seguidos"] = 0
            estado.update({"objetivo_pendiente": intencion, "esperando_imagen": True})
            respuesta.append("I can help you with that! Which item would you like to exchange? Upload a photo of it "
                             "and I'll identify it, so I can guide you through the exchange.")
            accion = "solicitar_imagen_para_objetivo"
            paso("deliberativa", "Falta saber la prenda: guarda el objetivo y pide una foto", intencion)

        else:
            estado["fallbacks_seguidos"] = 0
            respuesta.append(respuesta_de_intencion(intencion, texto["entidades"], prenda or "item"))
            if estado["objetivo_pendiente"] and intencion != estado["objetivo_pendiente"]:
                paso("deliberativa", "El cliente cambió de tema: se descarta el objetivo pendiente",
                     estado["objetivo_pendiente"])
                estado["objetivo_pendiente"] = None
            if vision is None:
                estado["esperando_imagen"] = False
            accion = "imagen_y_texto" if vision is not None else "respuesta_automatica"
            paso("deliberativa", "Responde con la plantilla de la intención",
                 f"{intencion}, prenda del contexto: {prenda or 'ninguna'}")

    return terminar(accion or "respuesta_automatica")

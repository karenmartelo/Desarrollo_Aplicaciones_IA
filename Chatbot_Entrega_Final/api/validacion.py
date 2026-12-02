# ------------------------------------------------------------
# Validación de las imágenes que sube el usuario
# ------------------------------------------------------------
# Antes de clasificar una foto se revisa que sea un archivo de imagen válido, que no sea
# demasiado grande ni demasiado pequeño y que tenga la calidad mínima para clasificarla.
# Cada validación devuelve un código HTTP y un mensaje claro para el cliente.

import io

import numpy as np
from PIL import Image, UnidentifiedImageError

import config


def resultado(valida, codigo=200, motivo="", mensaje="", imagen=None, detalle=None):
    return {"valida": valida, "codigo": codigo, "motivo": motivo, "mensaje": mensaje,
            "imagen": imagen, "detalle": detalle or {}}


def nitidez(gris):
    """
    Varianza del Laplaciano: mientras más bajo el valor, más borrosa está la imagen.
    """
    centro = gris[1:-1, 1:-1]
    laplaciano = (gris[:-2, 1:-1] + gris[2:, 1:-1] + gris[1:-1, :-2] + gris[1:-1, 2:] - 4 * centro)
    return float(laplaciano.var())


def validar_imagen(contenido, nombre_archivo):
    """
    Revisa el archivo en cinco pasos y devuelve la imagen abierta si pasa todas las validaciones.
    """
    # 1. Extensión permitida
    extension = nombre_archivo.rsplit(".", 1)[-1].lower() if "." in nombre_archivo else ""
    if extension not in config.EXTENSIONES_PERMITIDAS:
        return resultado(False, 400, "formato_no_permitido",
                         "This file type isn't supported. Please upload a JPG, PNG, WEBP or AVIF image.")

    # 2. Archivo no vacío y dentro del tamaño máximo
    tamano_mb = len(contenido) / (1024 * 1024)
    if len(contenido) == 0:
        return resultado(False, 400, "archivo_vacio", "The file is empty. Please upload the photo again.")
    if tamano_mb > config.TAMANO_MAXIMO_MB:
        return resultado(False, 413, "archivo_muy_grande",
                         f"The image is too large ({tamano_mb:.1f} MB). The maximum size is {config.TAMANO_MAXIMO_MB} MB.")

    # 3. Que realmente sea una imagen y no esté dañada
    try:
        Image.open(io.BytesIO(contenido)).verify()
        imagen = Image.open(io.BytesIO(contenido))
        imagen.load()
    except (UnidentifiedImageError, OSError, SyntaxError):
        return resultado(False, 400, "imagen_danada",
                         "I couldn't open this file as an image. It may be damaged, please try another photo.")

    # 4. Dimensiones
    ancho, alto = imagen.size
    if min(ancho, alto) < config.LADO_MINIMO:
        return resultado(False, 422, "imagen_muy_pequena",
                         f"The image is too small ({ancho}x{alto}). Please upload a larger photo of the item.")
    if max(ancho, alto) > config.LADO_MAXIMO:
        return resultado(False, 422, "imagen_muy_grande",
                         f"The image resolution is too high ({ancho}x{alto}). Please upload a smaller photo.")

    # 5. Calidad mínima: brillo, contraste y nitidez
    gris = np.asarray(imagen.convert("L").resize((256, 256)), dtype=float)
    brillo = float(gris.mean())
    contraste = float(gris.std())
    detalle = {"ancho": ancho, "alto": alto, "brillo": round(brillo, 1), "contraste": round(contraste, 1)}

    if brillo < config.BRILLO_MINIMO:
        return resultado(False, 422, "imagen_muy_oscura",
                         "The photo is too dark. Please take it again with better lighting.", detalle=detalle)
    if brillo > config.BRILLO_MAXIMO:
        return resultado(False, 422, "imagen_muy_clara",
                         "The photo is almost completely white. Please make sure the item is visible.", detalle=detalle)
    if contraste < config.CONTRASTE_MINIMO:
        return resultado(False, 422, "imagen_sin_contenido",
                         "I can't see any item in this photo. Please upload a photo of the clothing item.", detalle=detalle)

    # La nitidez solo se revisa en fotos grandes; en imágenes pequeñas como las de
    # Fashion-MNIST la ampliación ya las hace ver suaves
    if min(ancho, alto) >= 128:
        valor_nitidez = nitidez(gris)
        detalle["nitidez"] = round(valor_nitidez, 1)
        if valor_nitidez < config.NITIDEZ_MINIMA:
            return resultado(False, 422, "imagen_borrosa",
                             "The photo looks blurry. Please take a sharper photo of the item.", detalle=detalle)

    return resultado(True, imagen=imagen.convert("RGB"), detalle=detalle)

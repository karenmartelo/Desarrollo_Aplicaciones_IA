# ------------------------------------------------------------
# Preparación de las fotos reales para el clasificador visual
# ------------------------------------------------------------
# El modelo se entrenó con Fashion-MNIST, donde la prenda aparece clara, centrada y ocupando
# casi toda la imagen sobre un fondo negro. Una foto real suele tener la prenda más pequeña,
# descentrada y sobre un fondo claro, así que antes de clasificarla se acerca a ese formato:
#   1. Se recorta la prenda, detectando qué píxeles son distintos al color del fondo
#   2. Se convierte a escala de grises y se invierte si el fondo es claro
#   3. Se ajusta el contraste para aprovechar todo el rango de grises
#   4. Se centra en un cuadro negro de 28x28, igual que en Fashion-MNIST
# Este módulo solo usa PIL y NumPy, de forma que se puede probar sin cargar el modelo.

import numpy as np
from PIL import ImageOps

DIFERENCIA_FONDO = 40      # distancia mínima de color para considerar que un píxel no es fondo
MARGEN = 0.06              # margen que se deja alrededor de la prenda al recortarla


def es_formato_catalogo(imagen):
    """
    Indica si la imagen ya tiene el formato de Fashion-MNIST (pequeña, en escala de grises
    y con fondo oscuro), en cuyo caso no necesita recorte.
    """
    gris = np.asarray(imagen.convert("L"), dtype=float)
    color = np.asarray(imagen.convert("RGB"), dtype=float)
    es_gris = (np.abs(color[:, :, 0] - color[:, :, 1]).mean() < 3
               and np.abs(color[:, :, 1] - color[:, :, 2]).mean() < 3)
    borde = np.concatenate([gris[0, :], gris[-1, :], gris[:, 0], gris[:, -1]])
    return es_gris and borde.mean() < 40 and max(imagen.size) <= 256


def color_del_fondo(arreglo):
    """
    Estima el color del fondo con la mediana de una franja delgada en los cuatro bordes.
    """
    alto, ancho = arreglo.shape[:2]
    franja = max(1, int(0.03 * min(alto, ancho)))
    bordes = np.concatenate([
        arreglo[:franja].reshape(-1, 3), arreglo[-franja:].reshape(-1, 3),
        arreglo[:, :franja].reshape(-1, 3), arreglo[:, -franja:].reshape(-1, 3),
    ])
    return np.median(bordes, axis=0)


def recortar_prenda(imagen):
    """
    Recorta la región donde está la prenda. Si no logra separar la prenda del fondo
    (por ejemplo, con un fondo muy complejo), devuelve la imagen completa.
    """
    rgb = imagen.convert("RGB")
    arreglo = np.asarray(rgb, dtype=float)
    fondo = color_del_fondo(arreglo)
    distancia = np.sqrt(((arreglo - fondo) ** 2).sum(axis=2))
    mascara = distancia > DIFERENCIA_FONDO

    proporcion = mascara.mean()
    if proporcion < 0.01 or proporcion > 0.92:
        return rgb, False

    filas, columnas = np.where(mascara)
    # Se usan percentiles en lugar del mínimo y máximo para ignorar píxeles sueltos
    y0, y1 = np.percentile(filas, [1, 99]).astype(int)
    x0, x1 = np.percentile(columnas, [1, 99]).astype(int)
    alto, ancho = arreglo.shape[:2]
    margen_y = int(MARGEN * (y1 - y0 + 1))
    margen_x = int(MARGEN * (x1 - x0 + 1))
    caja = (max(0, x0 - margen_x), max(0, y0 - margen_y), min(ancho, x1 + margen_x + 1), min(alto, y1 + margen_y + 1))
    return rgb.crop(caja), True


def preparar_como_fashion_mnist(imagen, recorte=True):
    """
    Devuelve la imagen en escala de grises de 28x28, con la prenda clara sobre fondo negro.
    Con recorte=False se usa la preparación original de los avances anteriores.
    """
    if not recorte or es_formato_catalogo(imagen):
        gris = imagen.convert("L")
        # Preparación original: se invierte si la imagen en promedio es clara
        if np.asarray(gris).mean() > 127:
            gris = ImageOps.invert(gris)
        return ImageOps.pad(gris, (28, 28), color=0)

    recortada, _ = recortar_prenda(imagen)
    gris = recortada.convert("L")

    # Se invierte si el fondo (los bordes del recorte) es claro, para que el fondo quede negro
    arreglo = np.asarray(gris, dtype=float)
    borde = np.concatenate([arreglo[0, :], arreglo[-1, :], arreglo[:, 0], arreglo[:, -1]])
    if borde.mean() > 127:
        gris = ImageOps.invert(gris)

    gris = ImageOps.autocontrast(gris, cutoff=1)
    return ImageOps.pad(gris, (28, 28), color=0)

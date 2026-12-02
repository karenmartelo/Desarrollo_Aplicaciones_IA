# ------------------------------------------------------------
# Componente visual: clasificador de prendas y filtro de dominio
# ------------------------------------------------------------
# Carga el modelo entrenado en el notebook del componente visual (modelo_visual.pt):
# EfficientNet-B0 congelada con la capa nueva para las 10 clases de Fashion-MNIST.
# Además carga la EfficientNet-B0 original de ImageNet, que se usa como filtro para
# revisar que la foto realmente sea de una prenda antes de clasificarla.

import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

import config
from preparacion import preparar_como_fashion_mnist, es_formato_catalogo

if torch.cuda.is_available():
    DISPOSITIVO = "cuda"
else:
    DISPOSITIVO = "cpu"

# ------------------------------------------------------------
# 1. Modelo de prendas (Fashion-MNIST)
# ------------------------------------------------------------

punto_control = torch.load(config.RUTA_MODELO_VISUAL, map_location="cpu")
CLASES = punto_control["clases"]
CLASE_A_PRENDA = punto_control["clase_a_prenda"]


def crear_modelo_visual(n_clases):
    """
    Arma la misma estructura de red que se entrenó; los pesos se cargan desde el archivo.
    """
    red_base = efficientnet_b0(weights=None)
    n_caracteristicas = red_base.classifier[1].in_features
    red_base.classifier = nn.Identity()
    cabeza = nn.Sequential(nn.Dropout(0.4), nn.Linear(n_caracteristicas, n_clases))
    return nn.Sequential(red_base, cabeza)


modelo_visual = crear_modelo_visual(len(CLASES))
modelo_visual.load_state_dict(punto_control["modelo"])
modelo_visual = modelo_visual.to(DISPOSITIVO)
modelo_visual.eval()

# Misma preparación que en el entrenamiento
transformacion_visual = transforms.Compose([
    transforms.Resize(punto_control["tamano_imagen"]),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Nombre de cada clase como se menciona en la respuesta al cliente
NOMBRE_CLASE = {
    "T-shirt/top": "t-shirt or top", "Trouser": "pair of trousers", "Pullover": "pullover",
    "Dress": "dress", "Coat": "coat", "Sandal": "sandal", "Shirt": "shirt",
    "Sneaker": "sneaker", "Bag": "bag", "Ankle boot": "ankle boot",
}


def preparar_imagen(imagen, recorte=None):
    """
    Convierte la foto al formato de Fashion-MNIST (ver preparacion.py) y le aplica
    la transformación del modelo. recorte=None usa el valor de config.RECORTE_AUTOMATICO.
    """
    if recorte is None:
        recorte = config.RECORTE_AUTOMATICO
    imagen = preparar_como_fashion_mnist(imagen, recorte)
    return transformacion_visual(imagen).unsqueeze(0).to(DISPOSITIVO)


def clasificar_prenda(imagen, recorte=None):
    """
    Devuelve la clase más probable, la prenda del catálogo, su probabilidad y el top 3.
    """
    with torch.no_grad():
        salida = modelo_visual(preparar_imagen(imagen, recorte))
        probabilidades = torch.softmax(salida, dim=1)[0].cpu().numpy()

    orden = probabilidades.argsort()[::-1][:3]
    top3 = [{"clase": CLASES[i], "probabilidad": round(float(probabilidades[i]), 3)} for i in orden]
    clase = top3[0]["clase"]
    return {
        "clase": clase,
        "prenda": CLASE_A_PRENDA[clase],
        "nombre": NOMBRE_CLASE[clase],
        "probabilidad": top3[0]["probabilidad"],
        "top3": top3,
    }

# ------------------------------------------------------------
# 2. Filtro de dominio con la EfficientNet-B0 original de ImageNet
# ------------------------------------------------------------
# ImageNet tiene varias categorías de ropa, calzado y bolsas. Si la suma de la probabilidad
# de esas categorías es muy baja, la foto probablemente no es una prenda (una mascota,
# un paisaje, una persona) y el agente le pide al cliente otra foto.

PALABRAS_ROPA = [
    "jersey", "sweatshirt", "cardigan", "trench coat", "fur coat", "lab coat", "abaya", "kimono",
    "poncho", "jean", "miniskirt", "hoopskirt", "overskirt", "sarong", "swimming trunks", "bikini",
    "maillot", "brassiere", "suit", "pajama", "gown", "apron", "running shoe", "sandal",
    "cowboy boot", "clog", "loafer", "sock", "purse", "backpack", "mailbag", "wallet", "cowboy hat",
    "sombrero", "bonnet", "stole", "feather boa", "mitten", "vestment", "military uniform",
    "bow tie", "windsor tie", "cloak", "bib",
]

modelo_dominio = None
INDICES_ROPA = []
transformacion_dominio = None

if config.FILTRO_DOMINIO:
    pesos = EfficientNet_B0_Weights.DEFAULT
    modelo_dominio = efficientnet_b0(weights=pesos).to(DISPOSITIVO)
    modelo_dominio.eval()
    transformacion_dominio = pesos.transforms()
    categorias = pesos.meta["categories"]
    for indice, nombre in enumerate(categorias):
        if any(palabra in nombre.lower() for palabra in PALABRAS_ROPA):
            INDICES_ROPA.append(indice)
    CATEGORIAS_IMAGENET = categorias


def revisar_dominio(imagen):
    """
    Devuelve si la foto parece ser una prenda, la probabilidad acumulada de las
    categorías de ropa de ImageNet y la categoría más probable.
    """
    if modelo_dominio is None:
        return {"es_prenda": True, "revisado": False, "motivo": "filtro de dominio desactivado"}

    if es_formato_catalogo(imagen):
        return {"es_prenda": True, "revisado": False, "motivo": "imagen con formato de catálogo"}

    entrada = transformacion_dominio(imagen.convert("RGB")).unsqueeze(0).to(DISPOSITIVO)
    with torch.no_grad():
        probabilidades = torch.softmax(modelo_dominio(entrada), dim=1)[0].cpu().numpy()

    probabilidad_ropa = float(probabilidades[INDICES_ROPA].sum())
    top1 = int(probabilidades.argmax())
    es_prenda = probabilidad_ropa >= config.UMBRAL_DOMINIO or top1 in INDICES_ROPA
    return {
        "es_prenda": bool(es_prenda),
        "revisado": True,
        "probabilidad_ropa": round(probabilidad_ropa, 3),
        "categoria_imagenet": CATEGORIAS_IMAGENET[top1],
        "motivo": "" if es_prenda else "la imagen no parece ser una prenda de ropa",
    }


INFO_MODELO = {
    "modelo": f"EfficientNet-B0 con transferencia de aprendizaje ({punto_control.get('modelo_elegido', '')})",
    "clases": len(CLASES),
    "dispositivo": DISPOSITIVO,
    "filtro_dominio": modelo_dominio is not None,
    "recorte_automatico": config.RECORTE_AUTOMATICO,
}

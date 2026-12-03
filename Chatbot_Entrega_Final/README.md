# Asistente multimodal para una tienda de ropa en línea

Aplicación web que integra un chatbot con procesamiento de lenguaje natural, un clasificador de imágenes con
transferencia de aprendizaje y un agente inteligente híbrido que coordina ambos componentes. La interfaz está
hecha en Streamlit y los modelos se sirven con una API REST en Flask.

**Aplicación:** https://ourstore.streamlit.app

**API:** URL de Cloudflare Tunnel, que cambia cada vez que se levanta el túnel y se configura en los Secrets de la aplicación

![Arquitectura](docs/arquitectura.png)

## Estructura del proyecto

```
Proyecto_Final/
├── api/                          API REST en Flask (corre en el equipo local con GPU)
│   ├── api.py                    endpoints, manejo de errores y registro de cada petición
│   ├── agente.py                 agente híbrido: percepción, capa reactiva, capa deliberativa y acción
│   ├── clasificador_texto.py     intenciones (SVM + Bag of Words y reglas de palabras clave), entidades y casos sensibles
│   ├── clasificador_visual.py    prendas (EfficientNet-B0) y filtro de dominio (EfficientNet-B0 de ImageNet)
│   ├── preparacion.py            recorte de la prenda y ajuste de fotos reales al formato Fashion-MNIST
│   ├── validacion.py             validación de las imágenes que sube el usuario
│   ├── monitoreo.py              log JSON y métricas de operación
│   ├── nlp_utils.py              preprocesamiento de texto con NLTK
│   ├── config.py                 rutas y umbrales
│   ├── requirements.txt
│   └── modelos/                  modelo_texto.joblib, conocimiento.json y modelo_visual.pt
├── app/                          interfaz web en Streamlit (se publica en Streamlit Community Cloud)
│   ├── streamlit_app.py
│   ├── requirements.txt
│   ├── .streamlit/config.toml
│   └── assets/                   métricas, matrices de confusión y diagrama
├── notebooks/                    entrenamiento y evaluación de los modelos
│   ├── Chatbot_NLTK_KMA_VF.ipynb      componente conversacional; la sección 12 exporta los modelos para la API
│   └── Componente_Visual_KMA_VF.ipynb componente visual; genera modelo_visual.pt e imagenes_prueba
├── pruebas/
│   ├── evaluar_fotos_reales.py   accuracy del clasificador visual con fotos reales
│   └── fotos_reales/             fotos de Unsplash y Pexels organizadas por clase
├── iniciar_local.bat             abre la API y la aplicación en el equipo local
└── docs/
    └── arquitectura.png          diagrama de arquitectura
```

## Endpoints de la API

| Método | Ruta | Descripción |
|---|---|---|
| GET | `/health` | Estado de la API, modelos cargados y umbrales |
| GET | `/metricas` | Peticiones, errores, latencia, intenciones, acciones del agente y últimos eventos |
| POST | `/chat` | Recibe `{"mensaje": "..."}` y devuelve la intención, las entidades y la respuesta |
| POST | `/predict-image` | Recibe una imagen (`file`), la valida y devuelve la prenda con su probabilidad |
| POST | `/agente` | Recibe `mensaje`, `estado` y opcionalmente `file`; el agente decide y responde |

Los errores se devuelven en JSON con un código HTTP: 400 (petición o archivo no válido), 413 (imagen de más de
5 MB), 422 (imagen muy pequeña, oscura, borrosa, sin contenido o que no es una prenda) y 500 (error interno).

## Puesta en marcha

### 1. Exportar los modelos

1. Correr completo `notebooks/Componente_Visual_KMA_VF.ipynb`, que genera `modelo_visual.pt` y la carpeta
   `imagenes_prueba` dentro de `notebooks`.
2. Correr completo `notebooks/Chatbot_NLTK_KMA_VF.ipynb`; su última sección (12) guarda en `api/modelos` el
   modelo de texto, la base de conocimiento y una copia de `modelo_visual.pt`.
3. Revisar que en `api/modelos` estén `modelo_texto.joblib`, `conocimiento.json` y `modelo_visual.pt`.

### 2. Probar en el equipo local

En una terminal, con el entorno virtual activado:

```bash
cd Proyecto_Final/api
pip install -r requirements.txt
python api.py
```

En otra terminal:

```bash
cd Proyecto_Final/app
pip install -r requirements.txt
streamlit run streamlit_app.py
```

La aplicación abre en `http://localhost:8501` y se conecta a `http://localhost:5000`. En Windows también se puede
hacer doble clic en `iniciar_local.bat`, que abre la API y la aplicación en dos ventanas.

### 3. Publicar la API con Cloudflare Tunnel

Instalar cloudflared en Windows con `winget install --id Cloudflare.cloudflared` y, con la API corriendo,
ejecutar:

```bash
cloudflared tunnel --url http://localhost:5000
```

La URL tiene la forma `https://palabras-al-azar.trycloudflare.com` y cambia cada vez que se
levanta el túnel.

### 4. Publicar la aplicación en Streamlit Community Cloud

1. Subir el proyecto a GitHub.
2. En [share.streamlit.io](https://share.streamlit.io) elegir **Create app**, el repositorio, la rama y el archivo
   `Proyecto_Final/app/streamlit_app.py`.
3. En **Advanced settings → Secrets** agregar la URL de la API:
   ```toml
   API_URL = "https://palabras-al-azar.trycloudflare.com"
   ```
4. Cada vez que cambie la URL del túnel se actualiza el secret, o se escribe la nueva URL en la barra lateral de la
   aplicación.

### 5. Pruebas funcionales

Las pruebas se realizan directamente en la aplicación publicada: conversaciones de texto, identificación de prendas
con fotos, casos sensibles, mensajes fuera del dominio e imágenes no válidas. Cada petición queda registrada por el
monitoreo de la API, y en la pestaña de monitoreo de la aplicación se pueden revisar las métricas de operación y
descargar los eventos en CSV como evidencia.

### 6. Evaluación con fotos reales

1. Descargar de 3 a 5 fotos por clase de Unsplash o Pexels y guardarlas en la carpeta de su clase dentro de
   `pruebas/fotos_reales` (t-shirt_top, trouser, pullover, dress, coat, sandal, shirt, sneaker, bag o ankle_boot).
2. Con el entorno donde corre la API:
   ```bash
   cd Proyecto_Final/pruebas
   python evaluar_fotos_reales.py
   ```
3. El script compara la preparación original de la foto con la preparación con recorte automático de la
   prenda, guarda las evidencias en `evidencias_fotos_reales.csv` y deja en `app/assets` el resumen, la matriz de
   confusión y una lámina de ejemplos, que la aplicación muestra en la pestaña de métricas.

## Configuración

Los umbrales están en `api/config.py`. El recorte automático de la prenda está apagado, ya que en la
evaluación con fotos reales la preparación original obtuvo mejor accuracy por prenda, y se puede activar con la
variable de entorno `RECORTE_AUTOMATICO=1`. El filtro de dominio se puede desactivar con la variable de entorno
`FILTRO_DOMINIO=0` y su umbral se ajusta con `UMBRAL_DOMINIO` (0.20 por defecto).

Las reglas de palabras clave que complementan al clasificador de intenciones están en la lista `REGLAS_INTENCION`
de `api/clasificador_texto.py`; cada regla tiene el patrón que la activa, las palabras que la descartan y la
intención que asigna, de forma que se pueden agregar nuevas reglas sin reentrenar el modelo.

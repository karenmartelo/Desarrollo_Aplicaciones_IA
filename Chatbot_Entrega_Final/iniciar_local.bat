@echo off
REM ------------------------------------------------------------
REM Inicia la API de Flask y la aplicación de Streamlit en Windows
REM ------------------------------------------------------------
REM Activa el entorno virtual si está en la carpeta de arriba (..\.venv)
if exist ..\.venv\Scripts\activate.bat call ..\.venv\Scripts\activate.bat

start "API Flask" cmd /k "cd api && python api.py"
echo Esperando a que la API cargue los modelos...
timeout /t 25 /nobreak > nul
start "App Streamlit" cmd /k "cd app && streamlit run streamlit_app.py"

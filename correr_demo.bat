@echo off
rem Atalaya: abre la demo con doble clic. La primera vez crea el entorno virtual (necesita internet).
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo Creando el entorno virtual e instalando las librerias. Es solo la primera vez y necesita internet...
  python -m venv .venv || goto :error
  ".venv\Scripts\python.exe" -m pip install --upgrade pip
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto :error
)

if not exist "datos\riesgo_hoy.parquet" (
  echo Faltan los datos de la demo. Correr una vez, desde la carpeta de la tesis y con el Python de la tesis:
  echo     python demo\preparar_demo.py
  goto :error
)

echo.
echo Abriendo Atalaya en http://localhost:8501
echo Para cerrarla: cerrar esta ventana o apretar Ctrl + C.
echo.
start "" /b cmd /c "timeout /t 6 /nobreak >nul & start http://localhost:8501"
".venv\Scripts\python.exe" -m streamlit run app.py --server.headless true --server.port 8501
goto :eof

:error
echo.
echo Hubo un error. Revisar el mensaje de arriba.
pause

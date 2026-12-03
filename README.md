# Atalaya · panel de capacidad

Demo web de la tesis *Analítica y machine learning para el revenue management hotelero*. Es el panel que usaría el
administrador de un hotel: un calendario del mes con la demanda neta de cada noche, y las tres decisiones de la tesis
en acción, cada una con su resultado en euros.

- **Sobreventa** (panel de la noche): cuántas reservas aceptar, con el botón para aplicar el límite, las reservas que se
  espera que se cancelen y el resultado de esa noche, del mes y de la temporada contra la regla fija.
- **Estadía mínima** (debajo del calendario, y borde punteado en el calendario): la tarifa mínima para aceptar una
  estadía de 1 noche ese día, con la cadena que la explica y el botón para aplicarla.
- **Depósito** (vista Reservas): el depósito cobrado a cada reserva con el perfil elegido, el porqué de su riesgo y
  el recupero de cancelaciones del mes.

Arriba se elige el hotel, el perfil (**Equilibrado** o **Prudente**) y los supuestos. Es una **simulación sobre la
temporada 2017 (datos de test)**, no un sistema en producción. Toda decisión se calcula con las funciones de la tesis
(`utils_decisiones.py`, copiado sin modificar). La app no carga ningún modelo: los riesgos de cada reserva vienen
precalculados.

## Cómo correrla en la computadora

**Con doble clic:** abrir `correr_demo.bat`. La primera vez crea el entorno virtual e instala las librerías (necesita
internet, unos minutos); después abre sola en el navegador, en `http://localhost:8501`, **sin internet**.

**A mano**, desde la carpeta `demo/` (Python 3.11 o más nuevo):

```bash
python -m venv .venv
```

```bash
.venv\Scripts\python -m pip install -r requirements.txt
```

```bash
.venv\Scripts\python -m streamlit run app.py
```

La primera vez Streamlit pregunta un mail en la terminal: se saltea con Enter. Si después de editar un archivo la app
no muestra el cambio, cerrarla y volver a abrirla.

## Cuando cambie `data_processed/`

Desde la carpeta de la tesis, con el Python de la tesis (necesita xgboost, scikit-learn, shap y joblib; el entorno de
la demo no los tiene):

```bash
python demo/preparar_demo.py
```

Tarda unos 5 minutos. Copia los `utils_*.py` (y verifica con un hash que son idénticos) y los entregables, y
precalcula para cada reserva de cada noche del test:

- el **riesgo al reservar** (el del depósito), con el modelo final de cada hotel;
- el **riesgo hoy** (probabilidad residual, el de la sobreventa y la estadía mínima), a 7 y a 30 días, con
  `utils_residual.q_residual`;
- la explicación de cada uno por variable (SHAP).

Frena si no reproduce exactamente los entregables: el riesgo al reservar tiene que dar `cancel_pred_test` y la
`p_ajustada` del depósito, y la suma del riesgo hoy de cada noche, las cancelaciones esperadas de `demanda_neta`.

## Controles de que las cifras son las de la tesis

```bash
.venv\Scripts\python -m pip install -r requirements-dev.txt
```

```bash
.venv\Scripts\python -m pytest tests -v
```

19 pruebas. Además de que las decisiones reproducen los parquets del módulo 5, controlan que la temporada da las
cifras del documento técnico: sobreventa a 30 días +255.600 € frente a no sobrevender y +515.700 € frente a la regla
fija (599 reubicaciones contra 3.920), recupero del depósito 40,8% contra 25%, y estadía mínima +19.600 € y +31.500 €.
**Si un control falla, no se ajusta la app: se revisa por qué.**

## Qué hay en la carpeta

| Archivo | Qué es |
|---|---|
| `app.py` | El panel |
| `vistas.py` | Los cálculos de cada parte del panel (con `utils_decisiones.py`) y los gráficos |
| `preparar_demo.py` | Arma `datos/` a partir de `data_processed/` |
| `datos/` | Lo que lee la app (10,6 MB) |
| `utils_*.py` | Copias sin modificar de los de la tesis. **No editarlos** |
| `logo.png` | El logo de la presentación |
| `tests/test_cifras.py` | Los controles |
| `.streamlit/config.toml` | Colores y tipografía de la presentación |
| `correr_demo.bat` | Abre la demo con doble clic |

## Publicarla con un link (Streamlit Community Cloud, gratis)

El repositorio tiene que contener **solo esta carpeta `demo/`**, nada del resto de la tesis. El dataset original es
público (Antonio et al., 2019), así que publicar `datos/` no es un problema.

Se sube por la página de GitHub, sin usar git: en esta computadora el *Acceso controlado a carpetas* de Windows no
deja que git escriba en `Documentos`.

1. Crear una cuenta en [github.com](https://github.com) (si no hay). Arriba a la derecha, **+ → New repository**:
   nombre `atalaya`, **Public**, sin README ni `.gitignore` ni licencia. **Create repository**.
2. En la página del repositorio vacío, clic en el enlace **uploading an existing file**.
3. Abrir la carpeta `demo/` en el Explorador de Windows, seleccionar **todo menos `.venv`, `__pycache__` y
   `.pytest_cache`** (si aparecen) y arrastrarlo a la página. Esperar a que terminen de subir (unos 30 archivos,
   11 MB) y clic en **Commit changes**.
4. Revisar que en la raíz del repositorio se vean `app.py`, `vistas.py`, `requirements.txt`, los `utils_*.py`,
   `logo.png` y las carpetas `datos/` y `.streamlit/`. Si falta `.streamlit/`: **Add file → Create new file**, nombre
   `.streamlit/config.toml`, pegar el contenido del archivo local y **Commit changes**.
5. Entrar a [share.streamlit.io](https://share.streamlit.io) → **Continue with GitHub** y autorizarlo → **Create app** →
   **Deploy a public app from GitHub**. Repositorio `atalaya`, rama `main`, archivo principal `app.py`. En *App URL*
   se puede elegir el nombre (por ejemplo `atalaya-tesis`). En *Advanced settings*, Python 3.12 o 3.13. **Deploy**.
6. La primera vez tarda unos minutos (instala las librerías). Queda un link del tipo
   `https://atalaya-tesis.streamlit.app`: ese es el que se le pasa al jurado.
7. Para actualizarla después: en GitHub, **Add file → Upload files**, arrastrar los archivos que cambiaron (reemplazan a
   los anteriores) y **Commit changes**. La app se actualiza sola en uno o dos minutos.

**La app gratuita se "duerme" tras unos días sin uso** y tarda cerca de un minuto en despertar: abrir el link un rato
antes de mostrarla. La tipografía es Segoe UI: en una computadora con Windows se ve igual que la presentación; en otras
usa la tipografía del sistema.

## El día de la presentación

- [ ] El día anterior: correr los controles (`pytest`) y recorrer el guion completo una vez.
- [ ] Un rato antes: abrir el link público (para despertarlo) y, si se presenta con la computadora propia, la versión
      local (`correr_demo.bat`), que no depende del wifi.
- [ ] Recargar la página antes de empezar: vuelve a City Hotel, junio, noche del 30/06, perfil Equilibrado y supuestos
      por defecto, sin decisiones aplicadas. Navegador en pantalla completa (F11).
- [ ] Tener a mano el video de respaldo.

### Guion (unos 3 minutos)

1. **Calendario (30 s).** "Este es el panel del administrador: cada casilla es una noche de junio y el color, cuánta
   gente se espera que efectivamente se presente." Señalar el contraste entre el 11/06 (80%) y el 26/06 (100%).
2. **Sobreventa (60 s).** En el 30/06: "Acepta hasta 272 reservas, 46 más que las habitaciones, porque se espera que se
   cancelen 42 de las que ya están." Bajar a la lista: las de más riesgo hoy son un grupo reservado hace un año, y
   todas se cancelaron. "Aplicar límite." Resultado: +2.996 € esa noche, y en junio +42.364 € contra −89.729 € de la
   regla fija, con 37 reubicaciones contra 766.
3. **Estadía mínima (45 s).** Clic en el 25/06 (borde punteado): "Hoy, a 14 días, solo acepta 1 noche desde 196 €; la
   tarifa media de junio es 107 €." Leer la cadena: la noche se llena, la ocupa una estadía larga, chance de revenderla.
   Cambiar a **Prudente**: casi todos los bordes desaparecen.
4. **Reservas y depósito (45 s).** "Ver las reservas": riesgo al reservar y depósito cobrado, riesgo hoy. Clic en una:
   qué sube y qué baja su riesgo, y cuánto depósito se le pidió. Arriba, el recupero de junio: 45,7% contra 25%.
5. **Cierre (10 s).** "El sistema recomienda y cuantifica; el administrador decide." Volver a las slides.

### Video de respaldo

Con la app abierta: `Win + Alt + R` empieza y termina la grabación de la barra de juegos de Windows (el video queda en
`Videos\Capturas`). Alternativa: OBS Studio, grabando la ventana del navegador. Recorrer el guion completo, sin apuro.

## Notas

- **Dos riesgos por reserva.** El riesgo al reservar (el del depósito) se calcula el día en que entra la reserva. El
  riesgo hoy (el de la sobreventa y la estadía mínima) es el que le queda a 7 o 30 días de la noche: usar el primero
  para la sobreventa sobreestimaría las cancelaciones entre 2 y 11 veces. Las reservas hechas antes del período
  evaluado muestran "—" en el riesgo al reservar: el modelo aprendió con ellas.
- **La estadía mínima se decide por solicitud**, con la demanda neta del día en que llega. Como esa parte no depende de
  quien pide, la regla de la tesis se lee como una tarifa mínima para 1 noche, que cambia cada día; coincide con la
  decisión de la tesis en todas las solicitudes controladas.
- **Los resultados** salen del backtest de la tesis: en sobreventa solo cuentan las noches en que la demanda llegó a
  completar el hotel; en estadía mínima, las solicitudes reales de 1 noche; en depósito, las llegadas del mes.
- **Las explicaciones** (SHAP) cierran exactamente en el riesgo que muestra la app. En el riesgo hoy del City, cuyo
  modelo es un promedio de cinco, son aproximadas: la diferencia queda en "resto de las variables".
- Lo aplicado con los botones dura mientras la página esté abierta: al recargarla vuelve todo a cero.
- La versión anterior de la demo (pantallas por pasos) quedó en `demo_respaldo_2026-11-27/`, fuera de esta carpeta.

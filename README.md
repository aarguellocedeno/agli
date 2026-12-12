# AGLI

AGLI es un producto mínimo viable (MVP) de una aplicación web gamificada para el repaso postclase de **biología de grado séptimo**. Cada pregunta se elige según el desempeño del estudiante con un motor adaptativo que combina **BKT**, **IRT 2PL** y un **bandido contextual LinUCB**. El objetivo es mantener al estudiante en un reto adecuado: una probabilidad de acierto cercana al 72 %, ni tan fácil que aburra ni tan difícil que frustre.

Trabajo de grado de Ingeniería de Sistemas y Computación, Pontificia Universidad Javeriana Cali (2026).

- **Autoras:** Ana Gabriela Argüello Cedeño y Laura Isabel Olivero Álvarez
- **Director:** Mario Julián Mora Cardona

---

## Características

- **Repaso adaptativo:** sesiones de 10 preguntas, una a la vez, elegidas según el dominio y la habilidad del estudiante.
- **Motor explicable:** cada recomendación guarda sus componentes (probabilidades de BKT e IRT, utilidad, recompensa, bono de exploración) y una explicación en español. No se usan modelos de caja negra.
- **Gamificación tipo laboratorio vivo:** cada eje temático es una placa de Petri con 20 células que se iluminan según el dominio estimado por BKT.
- **Retroalimentación inmediata:** después de cada respuesta se indica si fue correcta y se ofrece una explicación desplegable («¿Por qué?»).
- **Sin datos personales:** el estudiante entra con un alias y acepta un consentimiento informado antes de empezar.
- **Modo investigador:** vista protegida con token que muestra, para cada participante, por qué el motor eligió cada eje y cada pregunta.

## Motor adaptativo

El motor está en el paquete `agli_engine/` y se organiza en tres modelos, cada uno con una función distinta:

| Módulo | Pregunta que responde | Uso en AGLI |
|---|---|---|
| **BKT** (`bkt_module.py`) | ¿El estudiante domina este eje? | Elige el eje, alimenta las colonias de células y activa el jefe de eje |
| **IRT 2PL** (`irt_module.py`) | ¿Qué tan difícil es esta pregunta para este estudiante? | Probabilidad de acierto por pregunta y habilidad θ del estudiante |
| **LinUCB** (`bandit_module.py`) | ¿Qué pregunta mostrar ahora? | Equilibra la cercanía al objetivo, lo aprendido y la exploración |

`engine.py` los integra en la clase `AdaptiveEngine`, con dos métodos: `next_item()` y `submit()`.

### Ciclo por pregunta

1. **Elección del eje:** BKT selecciona el eje no dominado con menor probabilidad de dominio P(L) que todavía tenga preguntas nuevas. Si las tres últimas preguntas fueron del mismo eje, se intercala otro.
2. **Probabilidad de acierto:** para cada pregunta candidata, un *stacker* logístico combina las predicciones de IRT y BKT:
   `P = σ(w0 + w_irt · logit(P_IRT) + w_bkt · logit(P_BKT))`
3. **Selección:** LinUCB puntúa cada candidata como
   `w_zpd · utilidad_ZPD + recompensa_estimada + α · incertidumbre`,
   donde `utilidad_ZPD = 1 − 2·|P − 0,72|`. Para dar variedad, se sortea entre las candidatas del mismo nivel de dificultad que la mejor y con puntaje cercano a ella.
4. **Actualización:** tras la respuesta se actualizan P(L) (BKT), θ (IRT, estimación MAP con todo el historial), los pesos de LinUCB y la gamificación.

**Recompensa del bandido:** `0,5 · 4P(1 − P) + 0,5 · ganancia_de_dominio`. La primera mitad premia las preguntas informativas (información de Fisher normalizada) y la segunda, las que hacen subir el dominio del eje.

**Jefe de eje:** cuando P(L) de un eje cruza 0,85, aparecen 3 preguntas difíciles; con 2 aciertos el eje queda dominado.

### Entrenamiento (`calibrate.py`)

| Modelo | Método |
|---|---|
| BKT | Un modelo por eje, estimado con EM (Baum-Welch) implementado en NumPy, con 20 reinicios aleatorios y cotas para evitar soluciones degeneradas |
| IRT 2PL | Estimación MAP conjunta con L-BFGS-B. La dificultad etiquetada (1–3) es el prior de *b* (`sd_b = 0,5`); la discriminación se estima en escala logarítmica (`sd_loga = 0,3`) |
| Stacker | Regresión logística sobre los logits de IRT y BKT |

Los parámetros resultantes se guardan en `params/engine_params.json`.

### Hiperparámetros del motor

| Parámetro | Valor | Significado |
|---|---|---|
| `target_prob` | 0,72 | Probabilidad de acierto objetivo |
| `alpha` | 0,3 | Peso del bono de exploración de LinUCB |
| `w_zpd` | 1,0 | Peso de la utilidad ZPD |
| `mastery_threshold` | 0,85 | P(L) que activa el jefe de eje |
| `boss_len` / `boss_pass` | 3 / 2 | Preguntas del jefe y aciertos necesarios |

## Gamificación

| Mecánica | Detalle |
|---|---|
| Puntos de experiencia | 100 XP base por acierto, multiplicados entre 1 y 3 según la brecha entre la dificultad de la pregunta y la habilidad del estudiante; el doble en el jefe de eje |
| Niveles | Un nivel nuevo cada 600 XP |
| Racha protegida | No se pierde al fallar una pregunta de exploración o con probabilidad de acierto menor a 0,25 |
| Colonias de células | 20 células por eje que reflejan el dominio estimado |
| Jefe de eje | Reto final antes de declarar un eje dominado |
| Insignias | 16 insignias: 12 de progreso (rachas, aciertos, niveles, sesiones) y 4 de dominio, una por eje |

## Datos

- **`banco_biologia_81_dificultad.csv`:** 81 preguntas de selección múltiple de la colección de ciencias naturales del Ministerio de Educación Nacional (Colombia Aprende), organizadas en los cuatro ejes de los Estándares Básicos de Competencias para grado séptimo:
  - Intercambio de energía entre los ecosistemas (21)
  - Procesos vitales y organización de los seres vivos (21)
  - Relación entre seres vivos y ecosistemas del mundo (20)
  - Herencia y mecanismos de evolución (19)

  La dificultad se asignó a priori con una rúbrica (demanda cognitiva, complejidad conceptual y carga del estímulo).

- **`bkt_interacciones.csv`:** 12.000 interacciones (300 estudiantes × 40 respuestas) obtenidas por aumento de datos y divididas **por estudiante** en entrenamiento (60 %), predicción (30 %) y prueba (10 %).

- **`data/`:**
  - `clave_respuestas.csv`: respuesta correcta de cada pregunta y si requiere figura. `crear_clave.py` genera o actualiza este archivo.
  - `explicaciones.csv`: explicación de la respuesta correcta («¿Por qué?»).
  - `enunciados_formato.json`: formato de los enunciados en párrafos.
  - `figuras_fuente.csv` y `figuras_originales/`: origen de las figuras.

  Las opciones de respuesta se reordenan con una semilla fija para que la letra correcta quede repartida entre A, B, C y D.

- **`static/img/preguntas/`:** imágenes de las preguntas que incluyen figuras.

## Resultados

**Modelos** (conjunto de prueba, 1.200 respuestas de 30 estudiantes):

| Modelo | AUC | Log-loss | Exactitud |
|---|---|---|---|
| Referencia (sin modelo) | 0,500 | 0,670 | 60,9 % |
| BKT | 0,758 | 0,561 | 70,9 % |
| IRT | 0,615 | 0,669 | 59,3 % |
| BKT + IRT (stacker) | 0,757 | 0,563 | 71,0 % |

**Tiempos:** el motor elige y procesa cada pregunta en menos de 1 ms en promedio (p95 = 0,83 ms), muy por debajo del requisito de 5 s.

**Prueba con usuarios:**

| Evaluación | Resultado |
|---|---|
| Usabilidad (SUS, n = 25) | 90,8 (referencia: 68) |
| Motivación percibida (n = 21) | 88,1 % de respuestas en 4 o 5 sobre 5 |

Las métricas de los modelos se obtuvieron con datos aumentados y la prueba con usuarios se hizo con estudiantes universitarios, no con estudiantes de grado séptimo.

## Tecnologías

- **Backend:** Python 3.13, Flask, Flask-SQLAlchemy, SQLite
- **Motor:** NumPy, SciPy
- **Calibración y evaluación:** pandas, scikit-learn
- **Frontend:** plantillas Jinja, HTML, CSS y JavaScript, sin librerías externas
- **Despliegue de la prueba:** PythonAnywhere

## Instalación

```bash
git clone <url-del-repositorio>
cd agli
python -m venv venv
# Windows
venv\Scripts\activate
# Linux / macOS
source venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` incluye todo lo necesario para calibrar, evaluar y ejecutar la app. En el servidor basta con `requirements-web.txt`, que no incluye scikit-learn.

## Uso

### Aplicación web

```bash
python app.py
```

Luego abrir `http://127.0.0.1:5000`. La base de datos se crea en `instance/agli.db`.

Variables de entorno opcionales:

| Variable | Uso |
|---|---|
| `AGLI_SECRET` | Clave secreta de Flask. **Cambiarla en producción.** |
| `AGLI_ADMIN_TOKEN` | Habilita el modo investigador (`/admin/motor?token=...`) y la exportación de respuestas en CSV (`/admin/exportar`). Sin token, esas rutas no existen. |
| `AGLI_DEMO=1` | Rellena las claves de respuesta faltantes con letras de prueba no verificadas. Solo para ver la app. |

### Motor y análisis

```bash
python calibrate.py          # Calibra BKT, IRT y el stacker → params/engine_params.json
python evaluate.py           # Recuperación de parámetros del EM y simulación de políticas
python metricas_modelos.py   # Exactitud, precisión, recall y matrices de confusión
python tabla_bkt.py          # Tabla de parámetros BKT por eje
python medir_tiempos.py      # Tiempos de entrenamiento y de respuesta del motor
python grid_calibracion.py   # Búsqueda en grilla de hiperparámetros de calibración
python grid_motor.py         # Búsqueda en grilla de hiperparámetros del motor (simulación)
python busqueda_grilla.py    # Búsqueda en grilla combinada
python leer_bandido.py       # Pesos que aprendió LinUCB, leídos desde instance/agli.db
```

Los reportes se guardan en `params/`. La calibración tarda alrededor de un minuto, casi todo en el EM de BKT.

### Pruebas

```bash
python prueba_flujo.py       # Flujo completo del estudiante, CSRF y exportación
python prueba_motor.py       # Modo investigador y explicaciones del motor
```

Ambas usan una base de datos temporal y no modifican `instance/agli.db`.

## Estructura del proyecto

```
agli/
├── app.py                      # Aplicación Flask (rutas)
├── config.py                   # Configuración y rutas de archivos
├── models.py                   # Modelos SQLAlchemy
├── agli_engine/                # Motor adaptativo
│   ├── bkt_module.py           # BKT: parámetros, actualización y EM
│   ├── irt_module.py           # IRT 2PL: calibración MAP y estimación de θ
│   ├── bandit_module.py        # LinUCB compartido (11 características)
│   ├── engine.py               # AdaptiveEngine: next_item() y submit()
│   └── gamification.py         # XP, niveles y racha protegida
├── servicios/                  # Lógica de la aplicación
│   ├── banco.py                # Carga del banco, clave y orden de opciones
│   ├── juego.py                # Conexión entre Flask, el motor y la base de datos
│   ├── insignias.py            # Catálogo y reglas de insignias
│   └── graficas.py             # Gráficas SVG del modo investigador
├── templates/                  # Vistas Jinja
├── static/                     # CSS, JavaScript e imágenes de preguntas
├── data/                       # Clave de respuestas, explicaciones y figuras
├── params/                     # Parámetros calibrados y reportes
├── instance/                   # Base de datos SQLite
├── banco_biologia_81_dificultad.csv
├── bkt_interacciones.csv
├── calibrate.py, evaluate.py, metricas_modelos.py, tabla_bkt.py, medir_tiempos.py
├── grid_calibracion.py, grid_motor.py, busqueda_grilla.py, leer_bandido.py
├── crear_clave.py
├── prueba_flujo.py, prueba_motor.py
├── requirements.txt
└── requirements-web.txt
```

## Limitaciones

- Los modelos se entrenaron con datos aumentados, no con respuestas de estudiantes reales.
- La prueba con usuarios se hizo con estudiantes universitarios, por lo que los resultados no se pueden generalizar a estudiantes de grado séptimo.
- El banco cubre solo biología de grado séptimo y tiene pocos ítems en algunos niveles.
- BKT no modela el olvido, y los parámetros de BKT e IRT no se recalibran en línea.
- No incluye aplicación móvil ni adaptaciones para necesidades educativas especiales.

## Trabajo futuro

- Validar AGLI con estudiantes de grado séptimo, con aval de un comité de ética, medición previa y grupo de comparación.
- Recalibrar BKT e IRT con respuestas reales.
- Evaluar el aporte de LinUCB con datos reales de uso.
- Ampliar y equilibrar el banco de preguntas.
- Agregar una guía inicial que explique los puntos, las insignias y las colonias.

## Referencias principales

- Corbett, A. T. y Anderson, J. R. (1995). Knowledge tracing: Modeling the acquisition of procedural knowledge. *User Modeling and User-Adapted Interaction*, 4(4), 253–278.
- Lord, F. M. (1980). *Applications of Item Response Theory to Practical Testing Problems*. Lawrence Erlbaum Associates.
- Li, L., Chu, W., Langford, J. y Schapire, R. E. (2010). A contextual-bandit approach to personalized news article recommendation. *Proc. WWW 2010*, 661–670.
- Brooke, J. (1996). SUS: A "quick and dirty" usability scale. En *Usability Evaluation in Industry*. Taylor & Francis.
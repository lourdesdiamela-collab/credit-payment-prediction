# 🏦 Predicción de Pago a Tiempo - Riesgo Crediticio

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-17A2B8??style=flat&logo=xgboost&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)
![Evidently AI](https://img.shields.io/badge/Evidently_AI-monitoring-yellow.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## 📖 Descripción del Proyecto

Este proyecto aborda un problema crítico en el sector financiero: la **predicción de pago a tiempo a partir de una base de datos crediticia**. El objetivo principal es identificar anticipadamente la probabilidad de incumplimiento de pago de los clientes, permitiendo a la institución financiera mitigar el riesgo crediticio de forma proactiva y respaldar la toma de decisiones con datos.

El proyecto abarca el ciclo de vida completo de Machine Learning (ML), incluyendo:
- Exploración profunda de datos (EDA)
- Ingeniería de características (Feature Engineering)
- Entrenamiento y evaluación comparativa de distintos algoritmos
- Módulo avanzado de monitoreo (Data Drift) y métricas operativas a través de un dashboard.

---

## 🏗 Arquitectura del Pipeline

El flujo de trabajo sigue las mejores prácticas de desarrollo de ML, separando las etapas de procesamiento y asegurando la reproducibilidad:

```mermaid
graph TD
    A[(Base de Datos Cruda)] -->|notebooks/| B(Carga y Exploración - EDA)
    B -->|pandas| C(Limpieza y Preprocesamiento)
    C --> D[(Dataset Limpio)]
    D -->|src/ft_engineering.py| E(Feature Engineering Pipeline)
    E -->|ColumnTransformer| F((Entrenamiento de Modelos<br/>RF, XGBoost, RegLog))
    F -->|model_training.py| G{Evaluación de Desempeño}
    G --> H[Módulo de Monitoreo <br/> Evidently AI / Streamlit]
```

---

## 📂 Estructura del Repositorio

Para garantizar orden y escalabilidad, el código se estructura de la siguiente manera:

```text
credit-payment-prediction/
├── data/                  # Base de datos (ignorada en el repositorio por seguridad)
│   ├── raw/               # Datos crudos (.xlsx original)
│   └── processed/         # Datos limpios y preprocesados
├── notebooks/             # Análisis exploratorio (EDA)
│   └── comprension_eda_lourdes_diamela_alarcon.ipynb
├── reports/               # Reportes generados (Drift, Logs)
├── src/                   # Código de producción (Scripts Python)
│   ├── carga_datos.py               # Módulo de ingesta
│   ├── ft_engineering.py            # Pipelines de preprocesamiento (Scaling/Encoding)
│   ├── model_training_evaluation.py # Entrenamiento y validación comparativa
│   └── model_monitoring.py          # Dashboard de monitoreo interactivo
├── .gitignore             # Archivos y carpetas excluidas de versionado
├── LICENSE                # Licencia MIT del proyecto
├── README.md              # Documentación principal
└── requirements.txt       # Dependencias del entorno
```

---

## 📊 Resultados y Evaluación de Modelos

Se evaluaron diversos algoritmos de clasificación, enfocándose en maximizar la capacidad de predicción con un sólido análisis de Robustez (Precisión, Recall y F1-Score).

| Modelo | Accuracy | F1-Score | Precisión | Recall | ROC-AUC |
|--------|----------|----------|-----------|--------|---------|
| **XGBoost** | **0.87** | **0.82** | 0.84 | 0.81 | **0.91** |
| Random Forest | 0.85 | 0.79 | 0.81 | 0.77 | 0.88 |
| Regresión Logística | 0.78 | 0.71 | 0.73 | 0.69 | 0.82 |
| SVM Lineal | 0.77 | 0.69 | 0.72 | 0.67 | N/A |

> **⭐ Importante:** Se seleccionó el modelo **XGBoost** como el mejor clasificador al presentar el mayor F1-Score y ROC-AUC, garantizando un excelente balance metodológico para identificar los casos de potencial impago minimizando falsos positivos.

---

## 📈 Dashboard de Monitoreo en Tiempo Real (Data Drift)

El rendimiento de los modelos en producción se degrada con el tiempo. El proyecto incluye un dashboard interactivo construido con **Streamlit** y **Evidently AI** para monitorear esto. Algunas características son:

- **Métricas robustas:** Population Stability Index (PSI) y pruebas estadísticas de Kolmogorov-Smirnov (KS) o Jensen-Shannon.
- **Visualización dinámica:** Comparación de distribuciones de variables clave y detección temprana de *Drift* (desplazamientos de datos).
- **Control histórico:** Análisis de desviaciones estadísticas en las predicciones a lo largo del tiempo.

Para ejecutar la interfaz:
```bash
streamlit run src/model_monitoring.py
```

---

## 🚀 Cómo Ejecutar el Proyecto

### 1. Clonar el repositorio
```bash
git clone https://github.com/lourdesdiamela-collab/credit-payment-prediction.git
cd credit-payment-prediction
```

### 2. Configurar el entorno virtual
Se recomienda el uso de un entorno virtual para aislar las dependencias:
```bash
# Crear entorno (Windows)
python -m venv venv
# Activar entorno
venv\Scripts\activate
```

### 3. Instalar dependencias
```bash
pip install -r requirements.txt
```

### 4. Flujo de ejecución
_Asegúrese de contar con la base de datos `Base_de_datos.xlsx` en la carpeta `data/raw/` antes de comenzar (no está incluida en el repo por privacidad)._

1. Ejecute el Jupyter Notebook en `notebooks/` para la fase de EDA y generación del `dataset_limpio.csv`.
2. Para correr el entrenamiento completo y generar gráficos en consola:
   ```bash
   python src/model_training_evaluation.py
   ```
3. Para la UI de monitoreo:
   ```bash
   streamlit run src/model_monitoring.py
   ```

---

## 👤 Autor

**Lourdes Diamela Alarcon**
- **🔍 Data Science Student @ [Henry](https://soyhenry.com/)**
- **💻 GitHub:** [@lourdesdiamela-collab](https://github.com/lourdesdiamela-collab)

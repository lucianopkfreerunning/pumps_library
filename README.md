# 💧 Image Analisys — Pumps Library

Librería en Python para la digitalización, modelación matemática y simulación hidráulica de curvas características de bombas centrífugas a partir de catálogos comerciales en formato PDF, aplicando **leyes de afinidad**.

> **Contexto Académico:** Proyecto desarrollado en el marco del *Programa IPre de Investigación en Pregrado* de la Escuela de Ingeniería, **Pontificia Universidad Católica de Chile (UC)**, por **Luciano Andrés Parada Orellana** bajo la supervisión del profesor **José Miguel Cardemil Iglesias** (Departamento de Ingeniería Mecánica y Metalúrgica).

---

## 📌 Descripción del Proyecto

En el diseño de redes hidráulicas existe históricamente un desacoplamiento operativo entre el cálculo de pérdidas de carga en tuberías y la selección de bombas centrífugas, ya que los fabricantes suelen entregar sus curvas características únicamente como gráficos estáticos en catálogos PDF.

Esta librería cierra esa brecha mediante un protocolo de visión por computadora y análisis numérico que:
1. **Digitaliza y reconstruye curvas** de desempeño desde catálogos comerciales (**Bell & Gossett**, series `e-80` y `e-1531`) mediante ensamblaje de sub-imágenes (`PyMuPDF`), filtrado de texto por reconocimiento óptico (`EasyOCR`), segmentación en escala de grises y algoritmos de crecimiento espacial basados en árboles KD (`SciPy`).
2. **Calibra y ajusta polinomios de tercer orden** ($R^2 > 0.90$) en unidades del Sistema Internacional (SI) para cada diámetro de rodete:
   $$H(Q) = a_3 Q^3 + a_2 Q^2 + a_1 Q + a_0$$
3. **Modela el desempeño hidráulico** orientado a objetos mediante la clase `BellAndGossett`, permitiendo interpolar alturas manométricas, graficar familias de curvas, calcular el **punto de operación** frente a curvas resistentes de tuberías y escalar el comportamiento hacia distintas velocidades de giro ($N_2$) aplicando las leyes de afinidad:
   $$Q_2 = Q_1 \left( \frac{N_2}{N_1} \right), \qquad H_2 = H_1 \left( \frac{N_2}{N_1} \right)^2$$

---

## ⚙️ Instalación

Puedes instalar la librería directamente desde GitHub utilizando `pip`:

```bash
pip install git+https://github.com/lucianopkfreerunning/pumps_library.git
```

*(Nota: Si en Windows el comando `pip` no es reconocido directamente, utiliza `py -m pip install git+https://github.com/lucianopkfreerunning/pumps_library.git`).*

### Requisitos
* Python $\ge 3.9$
* `numpy`
* `matplotlib`

---

## 🚀 Uso Rápido

### 1. Explorar el catálogo disponible con `info()`
La función `info()` permite navegar jerárquicamente por las marcas, series, modelos, velocidades nominales (RPM) y diámetros de rodete incluidos en la base de datos:

```python
from image_analisys import info

# Listar marcas disponibles
print(info())
# -> ['Bell_and_Gossett']

# Listar series de una marca
print(info("Bell_and_Gossett"))
# -> ['e-80', 'e-1531']

# Listar modelos dentro de una serie
print(info("Bell_and_Gossett", "e-80"))
```

### 2. Instanciar una bomba y modelar su desempeño
Utiliza la clase `BellAndGossett` para consultar curvas de funcionamiento, graficar familias de rodetes o encontrar puntos de operación:

```python
from image_analisys import BellAndGossett

# Instanciar un modelo específico (ajusta los parámetros según tu firma de __init__)
bomba = BellAndGossett(serie="e-80", modelo="2x2x9.5C", rpm=1750)

# Graficar la familia de curvas de rodetes
bomba.plot_impeller()
```

---

## 📂 Estructura del Repositorio

```text
pumps_library/
├── image_analisys/
│   ├── __init__.py                         # Exporta las clases y funciones principales
│   ├── creacion_clase.py                   # Implementación de BellAndGossett, leyes de afinidad e info()
│   └── Bombas/
│       └── Bell_and_Gossett/
│           └── datos/
│               └── diccionario_Bell_and_Gossett.pkl  # Base de datos calibrada (series e-80 y e-1531)
├── pyproject.toml                          # Configuración de empaquetado y dependencias
└── README.md
```

---

## 🔬 Validación y Alcance Actual

* **Fidelidad geométrica:** Los ajustes polinómicos reconstruidos alcanzan coeficientes de determinación $R^2 > 0.90$ respecto a las curvas originales de catálogo.
* **Validación experimental:** El enfoque de modelación polinómica fue contrastado experimentalmente en el banco de pruebas hidráulico del Departamento de Ingeniería Mecánica y Metalúrgica UC (bomba centrífuga Splendid BRS-350).
* **Trabajo futuro:**
  * Incorporar escalamiento continuo por recorte de diámetro de rodete ($D$) en las leyes de afinidad.
  * Integrar las curvas de altura neta positiva de succión requerida ($\text{NPSH}_R$) en los métodos de consulta.
  * Habilitar búsquedas inversas por punto de operación requerido $(Q, H)$.

---

## ✒️ Autores y Citación

* **Luciano Andrés Parada Orellana** — *Major en Ingeniería Mecánica, Pontificia Universidad Católica de Chile* (`lnparada@uc.cl`)
* **Prof. José Miguel Cardemil Iglesias** — *Departamento de Ingeniería Mecánica y Metalúrgica, Pontificia Universidad Católica de Chile* (`jmc@uc.cl`)

Si utilizas este código o la base de datos digitalizada en trabajos académicos o proyectos de ingeniería, por favor cita el informe asociado:

> Parada Orellana, L. A., & Cardemil Iglesias, J. M. (2026). *Desarrollo de una librería en Python para la modelación de curvas de desempeño de bombas mediante leyes de afinidad*. Programa IPre, Escuela de Ingeniería, Pontificia Universidad Católica de Chile.
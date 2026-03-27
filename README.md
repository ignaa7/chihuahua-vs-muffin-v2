# Clasificador de Imágenes: Chihuahua vs Muffin (Transfer Learning)

Clasificador binario de imágenes que distingue entre chihuahuas y muffins, construido utilizando Transfer Learning sobre MobileNetV2 y desplegado como una aplicación web interactiva con Streamlit.

## Demo

[Pruébalo aquí](https://chihuahua-vs-mffn-v2.streamlit.app)

---

## Modelo

- **Arquitectura:** MobileNetV2 preentrenado en ImageNet + Capa Densa (Feature Extraction)
- **Parámetros entrenables:** 128,129 (solo la nueva cabeza de clasificación)
- **Accuracy en test:** 100% sobre 144 imágenes
- **Test Loss:** 0.0085
- **Tiempo de entrenamiento:** ~57 segundos en GPU

### Técnicas utilizadas

- **Transfer Learning (Feature Extraction):** Reutilización de los pesos convolucionales de MobileNetV2 bloqueados (`trainable=False`) para extraer representaciones visuales complejas sin necesidad de reentrenarlas.
- **GlobalAveragePooling2D:** Reducción de la dimensionalidad espacial antes de la capa de clasificación.
- **Dropout (0.3 y 0.2):** Aplicado en las capas densas finales para prevenir el sobreajuste.
- **Data Augmentation:** Rotación, zoom, flip horizontal y ajustes de contraste aplicados en tiempo de ejecución.
- **EarlyStopping:** Detención automática del entrenamiento al dejar de mejorar el `val_loss`.

---

## Dataset

El conjunto de datos utilizado es intencionalmente pequeño para demostrar la eficacia del Transfer Learning frente al entrenamiento desde cero.

| Elemento | Descripción |
|---|---|
| Total imágenes | 1088 |
| Clases | Chihuahua / Muffin |
| Tamaño de imagen | 160 x 160 px |
| Train / Val / Test | 800 / 144 / 144 |

---

## Estructura del repositorio

    app.py                         # Interfaz web y lógica de la aplicación Streamlit
    modelo_chihuahua_muffin.keras  # Modelo MobileNetV2 entrenado y exportado
    requirements.txt               # Lista de dependencias del proyecto
    README.md                      # Documentación del proyecto

---

## Ejecución local

**Prerrequisito:** Este proyecto requiere **Python 3.9 o 3.10**.

Para probar la aplicación en tu entorno local:

1. Clona este repositorio:
    ```bash
    git clone https://github.com/TU-USUARIO/TU-REPO.git
    cd TU-REPO
    ```

2. Instala las dependencias necesarias:
    ```bash
    pip install -r requirements.txt
    ```

3. Ejecuta la aplicación de Streamlit:
    ```bash
    streamlit run app.py
    ```

---

## Dependencias

- `streamlit`
- `tensorflow==2.12.0` (o `2.10.0` para entorno local en Windows con GPU)
- `numpy>=1.23.5,<1.25.0`
- `Pillow`
- `streamlit-paste-button`

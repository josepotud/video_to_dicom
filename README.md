# Video to DICOM Pipeline

Este proyecto es una herramienta para procesar videos médicos grabados de una pantalla (ej. usando un teléfono móvil) y convertirlos en un volumen DICOM real compatible con PACS y visores médicos. 

Permite posteriormente hacer Reconstrucciones Multiplanares (MPR) del Axial al Sagital y Coronal.

## Características

- **Estabilización de Video Avanzada**: Utiliza algoritmos de Optical Flow + RANSAC para estabilizar la grabación y fijar el monitor sin engañarse por las imágenes médicas cambiantes del interior. (Soporta también ECC y Template Matching de forma inactiva).
- **Detección Automática con YOLO**: Localiza automáticamente el área de interés o la pantalla médica de la imagen estabilizada y calcula una caja unificada de recorte.
- **Limpieza de Duplicados**: Deshecha los fotogramas idénticos si la grabación está pausada en un corte específico.
- **Exportación a DICOM (3D)**: Convierte los frames extraídos a formato DICOM, conservando un espaciado geométrico coherente para cargar en OsiriX, Horos, RadiAnt, etc.

## Estructura del Código (Modular)

El core monolítico ha sido refactorizado en módulos limpios:
- `alignment.py`: Contiene funciones que gestionan la estabilización (Optical Flow, Template Matching, ECC).
- `detection.py`: Envuelve el modelo YOLO para la búsqueda y extracción de coordenadas de recorte unificadas.
- `dicom_export.py`: Función responsable de tomar las imágenes base (PNG/JPG) y transformarlas a `.dcm` con su metadata.
- `tc_pipeline.py`: El script organizador que ejecuta el pipeline paso a paso importando los submódulos.

## Requisitos y Configuración

El proyecto usa Python 3. Se recomienda un entorno virtual. Necesitas instalar:

```bash
pip install opencv-python numpy pillow pydicom ultralytics
```

Otras dependencias están dentro del stack estándar o de YOLO. `ultralytics` descargará automáticamente la red `yolo11s.pt` en la primera ejecución.

## Uso

1. Ubica tu vídeo `.mp4` en el directorio.
2. Modifica la parte inferior de `tc_pipeline.py` para especificar tu archivo a procesar (`VIDEO_ORIGINAL`) y los parámetros (`SLICE_THICKNESS`, `PIXEL_SPACING`).
3. Ejecuta el pipeline:

```bash
python tc_pipeline.py
```

El log imprimirá el progreso (alineación usando el algoritmo actual activo, recorte estadístico global por YOLO, filtrado de frames clonados, y exportación de la serie DICOM). El resultado final se alojará dentro de la carpeta `resultado_dicom_final/`.

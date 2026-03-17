import os
import cv2
import numpy as np
import glob
import shutil

# Importar los nuevos módulos
from alignment import calcular_matriz_transformacion_of, calcular_matriz_transformacion_ecc
from detection import cargar_modelo_yolo, obtener_cajas_yolo, calcular_caja_unificada
from dicom_export import crear_dicom

# ==========================================
# FUNCIÓN ORQUESTADORA
# ==========================================
def procesar_video(video_entrada, carpeta_frames, modelo_yolo_path, umbral_diferencia, clase_objetivo=-1, margen=20, metodo_alineacion="optical_flow"):
    """
    Procesa el video con alineación de imagen completa, luego detecta con YOLO una caja global.
    metodo_alineacion puede ser "optical_flow", "ecc", o "template" (este último requiere interacción).
    """
    print(f"\n--- PASADA 1: Alineación global ({metodo_alineacion}) y YOLO ---")
    
    # Limpiar carpetas temporales de ejecuciones anteriores
    if os.path.exists(carpeta_frames):
        shutil.rmtree(carpeta_frames)
    
    carpeta_alineados = "./temp_alineados_sota"
    if os.path.exists(carpeta_alineados):
        shutil.rmtree(carpeta_alineados)
        
    os.makedirs(carpeta_alineados, exist_ok=True)
    os.makedirs(carpeta_frames, exist_ok=True)
    
    model = cargar_modelo_yolo(modelo_yolo_path)

    cap = cv2.VideoCapture(video_entrada)
    if not cap.isOpened():
        print("Error al leer el vídeo.")
        return False
        
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    ret, frame_inicial = cap.read()
    if not ret: return False
    
    prev_gray = cv2.cvtColor(frame_inicial, cv2.COLOR_BGR2GRAY)
    
    # Guardar el frame 1 como base de la pirámide
    cv2.imwrite(os.path.join(carpeta_alineados, "frame_0001.png"), frame_inicial)
    
    # Analizar el frame inicial con YOLO
    cajas_detectadas = []
    cajas_iniciales = obtener_cajas_yolo(frame_inicial, model, clase_objetivo)
    cajas_detectadas.extend(cajas_iniciales)

    # Inicializar la matriz acumulativa de movimiento (Identidad 3x3)
    transformacion_acumulada = np.eye(3, dtype=np.float32)

    frame_idx = 1
    while True:
        ret, frame_actual = cap.read()
        if not ret: break
        frame_idx += 1
        
        curr_gray = cv2.cvtColor(frame_actual, cv2.COLOR_BGR2GRAY)
        
        if frame_idx % 30 == 0:
            print(f"  Calculando y estabilizando frame {frame_idx}/{total_frames}...")
            
        # 1. Obtener la matriz de movimiento entre ESTE frame y el ANTERIOR según el método
        if metodo_alineacion == "optical_flow":
            matriz_relativa = calcular_matriz_transformacion_of(prev_gray, curr_gray)
        elif metodo_alineacion == "ecc":
            matriz_relativa = calcular_matriz_transformacion_ecc(prev_gray, curr_gray)
        else:
            print(f"Método {metodo_alineacion} no soportado o requiere interfaz interactiva.")
            return False
            
        # Convertirla a 3x3 temporalmente para poder multiplicarla (acumularla)
        matriz_relativa_3x3 = np.vstack([matriz_relativa, [0, 0, 1]])
        
        # Acumulamos el movimiento. Esto vincula el frame actual matemáticamente al frame 1 original
        transformacion_acumulada = transformacion_acumulada @ matriz_relativa_3x3
        
        # Extraemos la matriz 2x3 de la acumulada para aplicarla a la imagen
        matriz_final_2x3 = transformacion_acumulada[:2, :]
        
        # 2. Deformar/Alinear la imagen actual para que encaje como un puzzle con el Frame 1
        frame_alineado = cv2.warpAffine(frame_actual, matriz_final_2x3, (width, height), borderMode=cv2.BORDER_CONSTANT)
        
        # Guardar en temporal
        cv2.imwrite(os.path.join(carpeta_alineados, f"frame_{frame_idx:04d}.png"), frame_alineado)
        
        # 3. Yolo busca la pantalla sobre el frame ya estabilizado
        cajas_nuevas = obtener_cajas_yolo(frame_alineado, model, clase_objetivo)
        cajas_detectadas.extend(cajas_nuevas)
                
        # Preparar la siguiente iteración
        prev_gray = curr_gray

    cap.release()
            
    caja_global = calcular_caja_unificada(cajas_detectadas, margen, width, height)
    if not caja_global:
        print("No se detectó ningún objeto en el vídeo con YOLO.")
        return False
        
    global_x1, global_y1, global_x2, global_y2 = caja_global
    
    print(f"Caja global unificada calculada sobre metadatos estabilizados: [{global_y1}:{global_y2}, {global_x1}:{global_x2}]")
    
    # PASADA 2: Recortar y Guardar Definitivos
    print("\n--- PASADA 2: Recortando imágenes estabilizadas y purificando frames (Duplicados) ---")
    archivos_alineados = sorted(glob.glob(os.path.join(carpeta_alineados, "*.png")))
    
    contador_guardados = 0
    gris_anterior = None
    
    for ruta in archivos_alineados:
        img_alineada = cv2.imread(ruta)
        frame_recortado = img_alineada[global_y1:global_y2, global_x1:global_x2]
        if frame_recortado.size == 0: continue
            
        gris_actual = cv2.cvtColor(frame_recortado, cv2.COLOR_BGR2GRAY)
        gris_resized = cv2.resize(gris_actual, (500, 500)) # Opcion rapida para la resta
        
        if gris_anterior is None:
            contador_guardados += 1
            cv2.imwrite(os.path.join(carpeta_frames, f"frame_{contador_guardados:04d}.png"), frame_recortado)
            gris_anterior = gris_resized
        else:
            diferencia = cv2.absdiff(gris_resized, gris_anterior)
            if np.mean(diferencia) > umbral_diferencia:
                contador_guardados += 1
                cv2.imwrite(os.path.join(carpeta_frames, f"frame_{contador_guardados:04d}.png"), frame_recortado)
                gris_anterior = gris_resized

    # Limpiar basurero
    shutil.rmtree(carpeta_alineados, ignore_errors=True)

    print(f"Pasada 2 completada!!! {contador_guardados} frames geométricamente perfectos guardados.")
    return contador_guardados > 0


# ==========================================
# EJECUCIÓN PRINCIPAL
# ==========================================
if __name__ == "__main__":
    # 1. Configuración de Archivos
    VIDEO_ORIGINAL = "WhatsApp Video 2026-03-11 at 13.21.40 (3).mp4"
    CARPETA_FRAMES = "./temp_frames"
    CARPETA_DICOM = "./resultado_dicom_final/" + VIDEO_ORIGINAL.split(".mp4")[0]
    
    # 2. Configuración YOLO y Alineación
    MODELO_YOLO = "yolo11s.pt"    
    UMBRAL_DIFERENCIA = 5.0  # Diferencia media para considerar que el frame cambió
    MARGEN_RECORTE = 30 # Píxeles extra alrededor de la caja de YOLO
    CLASE_OBJETIVO = -1
    METODO_ALINEACION = "optical_flow" # Puede ser "optical_flow" o "ecc"
    
    # Parámetros DICOM para reconstrucción volumétrica (MPR)
    PIXEL_SPACING = [1.0, 1.0] # Resolución XY real (en mm).
    SLICE_THICKNESS = 2.0      # Grosor del corte simulado Z (en mm).
    
    try:
        exito = procesar_video(VIDEO_ORIGINAL, CARPETA_FRAMES, MODELO_YOLO, UMBRAL_DIFERENCIA, CLASE_OBJETIVO, MARGEN_RECORTE, METODO_ALINEACION)
        if exito:
            crear_dicom(CARPETA_FRAMES, CARPETA_DICOM, PIXEL_SPACING, SLICE_THICKNESS)
            print("\n>>> PIPELINE COMPLETADO CON ÉXITO <<<")
        else:
            print("\nError: No se guardó ningún frame.")
    except Exception as e:
        print(f"\nError durante la ejecución: {e}")

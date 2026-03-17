import os
import cv2
import numpy as np
import glob
import shutil
from PIL import Image
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import generate_uid

try:
    from ultralytics import YOLO
except ImportError:
    print("Por favor, instala ultralytics: pip install ultralytics")
    exit(1)

# ==========================================
# 1. FUNCIÓN DE ALINEACIÓN SOTA (OPTICAL FLOW + RANSAC)
# ==========================================
def calcular_matriz_transformacion(prev_gray, curr_gray):
    """
    Calcula el movimiento relativo de la cámara entre el frame anterior y el actual.
    Utiliza Optical Flow (Lucas-Kanade) para seguir puntos clave (Features) y RANSAC
    para discriminar qué se mueve de verdad (la imagen médica) frente a qué está quieto
    en el mundo real (el monitor o la habitación).
    """
    # 1. Detectar puntos fuertemente contrastados (esquinas, bordes del monitor, texto fijo)
    # Buscamos muchos puntos (hasta 1000) repartidos por toda la imagen.
    prev_pts = cv2.goodFeaturesToTrack(prev_gray,
                                     maxCorners=1000,
                                     qualityLevel=0.01,
                                     minDistance=30,
                                     blockSize=3)
                                     
    if prev_pts is None:
        return np.eye(2, 3, dtype=np.float32)

    # 2. Seguir esos mismos puntos en el frame actual (Optical Flow)
    curr_pts, status, err = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, prev_pts, None)
    
    # 3. Filtrar puntos perdidos por el flow
    idx = np.where(status==1)[0]
    prev_pts = prev_pts[idx]
    curr_pts = curr_pts[idx]
    
    if len(prev_pts) < 10:
        # Si perdemos el rastro (ej. flash negro), no movemos la imagen
        return np.eye(2, 3, dtype=np.float32)

    # 4. Calcular la transformación Rígida Afín (Traslación + Rotación + Escala) usando RANSAC.
    # *** Magia del RANSAC ***: Descubrirá estadísticamente qué puntos se mueven juntos en bloque
    # (el movimiento de tu mano grabando el monitor) y qué puntos se mueven de forma caótica o diferente
    # (el interior del escáner CT). Ignorará el CT y se anclará al monitor de forma automática.
    matriz_transformacion, inliers = cv2.estimateAffinePartial2D(curr_pts, prev_pts, method=cv2.RANSAC, ransacReprojThreshold=2.0)
    
    if matriz_transformacion is None:
        return np.eye(2, 3, dtype=np.float32)
        
    return matriz_transformacion

# ==========================================
# 2. FUNCIÓN DE RECORTE, EXTRACCIÓN Y ESTABILIZACIÓN SOTA
# ==========================================
def procesar_video_sota(video_entrada, carpeta_frames, modelo_yolo, umbral_diferencia, clase_objetivo=-1, margen=20):
    """
    Procesa el video con alineación de imagen completa, luego detecta con YOLO una caja global.
    """
    print("\n--- PASADA 1: Alineación global de toda la imagen (Optical Flow + RANSAC) y YOLO ---")
    
    # Limpiar carpetas temporales de ejecuciones anteriores
    if os.path.exists(carpeta_frames):
        shutil.rmtree(carpeta_frames)
    
    carpeta_alineados = "./temp_alineados_sota"
    if os.path.exists(carpeta_alineados):
        shutil.rmtree(carpeta_alineados)
        
    os.makedirs(carpeta_alineados, exist_ok=True)
    os.makedirs(carpeta_frames, exist_ok=True)
    
    print(f"Cargando modelo YOLO: {modelo_yolo}")
    model = YOLO(modelo_yolo)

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
    results = model(frame_inicial, verbose=False)
    for r in results:
        for box in r.boxes:
            if clase_objetivo != -1 and int(box.cls[0]) != clase_objetivo: continue
            cajas_detectadas.append(box.xyxy[0].cpu().numpy())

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
            
        # 1. Obtener la matriz de movimiento entre ESTE frame y el ANTERIOR
        matriz_relativa = calcular_matriz_transformacion(prev_gray, curr_gray)
        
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
        results = model(frame_alineado, verbose=False)
        for r in results:
            for box in r.boxes:
                if clase_objetivo != -1 and int(box.cls[0]) != clase_objetivo: continue
                cajas_detectadas.append(box.xyxy[0].cpu().numpy())
                
        # Preparar la siguiente iteración
        prev_gray = curr_gray

    cap.release()
            
    if not cajas_detectadas:
        print("No se detectó ningún objeto en el vídeo con YOLO.")
        return False
        
    # Calcular CAJA UNIFICADA
    cajas_np = np.array(cajas_detectadas)
    global_x1 = int(np.min(cajas_np[:, 0])) - margen
    global_y1 = int(np.min(cajas_np[:, 1])) - margen
    global_x2 = int(np.max(cajas_np[:, 2])) + margen
    global_y2 = int(np.max(cajas_np[:, 3])) + margen
    
    global_x1 = max(0, global_x1)
    global_y1 = max(0, global_y1)
    global_x2 = min(width, global_x2)
    global_y2 = min(height, global_y2)
    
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
# 3. FUNCIÓN DE CREACIÓN DICOM
# ==========================================
def crear_dicom(carpeta_frames, carpeta_dicom, pixel_spacing=[1.0, 1.0], slice_thickness=1.0):
    print("\n--- PASO 3: Generando volumen DICOM ---")
    os.makedirs(carpeta_dicom, exist_ok=True)
    archivos_png = sorted(glob.glob(os.path.join(carpeta_frames, "*.png")))
    
    if not archivos_png:
        print("No hay frames para procesar a DICOM.")
        return
        
    study_uid = generate_uid()
    series_uid = generate_uid()

    for idx, ruta_png in enumerate(archivos_png):
        imagen = Image.open(ruta_png).convert('L')
        if idx == 0:
            target_size = imagen.size
        else:
            if imagen.size != target_size:
                imagen = imagen.resize(target_size, Image.Resampling.LANCZOS)

        matriz = np.array(imagen)

        file_meta = FileMetaDataset()
        file_meta.MediaStorageSOPClassUID = '1.2.840.10008.5.1.4.1.1.2'
        file_meta.MediaStorageSOPInstanceUID = generate_uid()
        file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian

        ds = FileDataset(None, {}, file_meta=file_meta, preamble=b"\0" * 128)
        ds.PatientName = "Paciente^VideoTAC"
        ds.PatientID = "123456"
        ds.StudyInstanceUID = study_uid
        ds.SeriesInstanceUID = series_uid
        ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
        ds.SOPClassUID = file_meta.MediaStorageSOPClassUID
        ds.Modality = "CT"
        ds.SeriesNumber = 1
        ds.InstanceNumber = idx + 1 
        
        # Referencias espaciales críticas para MPR
        # Z debe disminuir progresivamente (recorre el paciente de superior a inferior)
        # para que la reconstrucción Sagital/Coronal no salga espacialmente "del revés" boca abajo
        pos_z = float(-(idx * slice_thickness))
        
        ds.ImagePositionPatient = [0.0, 0.0, pos_z]
        ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        ds.SliceLocation = pos_z
        ds.PixelSpacing = pixel_spacing
        ds.SliceThickness = slice_thickness
        ds.SpacingBetweenSlices = slice_thickness

        ds.Rows, ds.Columns = matriz.shape
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.SamplesPerPixel = 1
        ds.BitsStored = 8
        ds.BitsAllocated = 8
        ds.HighBit = 7
        ds.PixelRepresentation = 0
        ds.PixelData = matriz.tobytes()
        ds.is_little_endian = True
        ds.is_implicit_VR = False

        ds.save_as(os.path.join(carpeta_dicom, f"CT_{idx+1:04d}.dcm"))
        
    print(f"Proceso DICOM completado: {len(archivos_png)} archivos generados.")


# ==========================================
# EJECUCIÓN PRINCIPAL
# ==========================================
if __name__ == "__main__":
    # 1. Configuración de Archivos
    VIDEO_ORIGINAL = "WhatsApp Video 2026-03-11 at 13.21.40 (3).mp4"
    CARPETA_FRAMES = "./temp_frames"
    CARPETA_DICOM = "./resultado_dicom_final/" + VIDEO_ORIGINAL.split(".mp4")[0]
    
    # 2. Configuración YOLO
    MODELO_YOLO = "yolo11s.pt"    
    UMBRAL_DIFERENCIA = 5.0  # Diferencia media para considerar que el frame cambió
    MARGEN_RECORTE = 30 # Píxeles extra alrededor de la caja de YOLO
    CLASE_OBJETIVO = -1
    
    # Parámetros DICOM para reconstrucción volumétrica (MPR)
    PIXEL_SPACING = [1.0, 1.0] # Resolución XY real (en mm).
    SLICE_THICKNESS = 2.0      # Grosor del corte simulado Z (en mm).
    
    try:
        exito = procesar_video_sota(VIDEO_ORIGINAL, CARPETA_FRAMES, MODELO_YOLO, UMBRAL_DIFERENCIA, CLASE_OBJETIVO, MARGEN_RECORTE)
        if exito:
            crear_dicom(CARPETA_FRAMES, CARPETA_DICOM, PIXEL_SPACING, SLICE_THICKNESS)
            print("\n>>> PIPELINE COMPLETADO CON ÉXITO <<<")
        else:
            print("\nError: No se guardó ningún frame.")
    except Exception as e:
        print(f"\nError durante la ejecución: {e}")

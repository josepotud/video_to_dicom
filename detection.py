import numpy as np
try:
    from ultralytics import YOLO
except ImportError:
    print("Por favor, instala ultralytics: pip install ultralytics")
    exit(1)

def cargar_modelo_yolo(modelo_path):
    print(f"Cargando modelo YOLO: {modelo_path}")
    return YOLO(modelo_path)

def obtener_cajas_yolo(frame, model, clase_objetivo=-1):
    """
    Analiza un frame con YOLO y devuelve una lista de cajas detectadas [x1, y1, x2, y2].
    Sirve para acotar la búsqueda a una clase concreta si se especifica.
    """
    cajas = []
    results = model(frame, verbose=False)
    for r in results:
        for box in r.boxes:
            if clase_objetivo != -1 and int(box.cls[0]) != clase_objetivo: 
                continue
            cajas.append(box.xyxy[0].cpu().numpy())
    return cajas

def calcular_caja_unificada(cajas_detectadas, margen, width, height):
    """
    Dado un conjunto de cajas detectadas a lo largo del tiempo,
    calcula una única caja global (con margen) que las englobe todas,
    restringida por los bordes de la imagen.
    """
    if not cajas_detectadas:
        return None
        
    cajas_np = np.array(cajas_detectadas)
    global_x1 = int(np.min(cajas_np[:, 0])) - margen
    global_y1 = int(np.min(cajas_np[:, 1])) - margen
    global_x2 = int(np.max(cajas_np[:, 2])) + margen
    global_y2 = int(np.max(cajas_np[:, 3])) + margen
    
    global_x1 = max(0, global_x1)
    global_y1 = max(0, global_y1)
    global_x2 = min(width, global_x2)
    global_y2 = min(height, global_y2)
    
    return (global_x1, global_y1, global_x2, global_y2)

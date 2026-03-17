import cv2
import numpy as np

# ==========================================
# 1. OPTICAL FLOW + RANSAC (Actual/SOTA)
# ==========================================
def calcular_matriz_transformacion_of(prev_gray, curr_gray):
    """
    Calcula el movimiento relativo de la cámara entre el frame anterior y el actual.
    Utiliza Optical Flow (Lucas-Kanade) para seguir puntos clave y RANSAC.
    """
    prev_pts = cv2.goodFeaturesToTrack(prev_gray,
                                     maxCorners=1000,
                                     qualityLevel=0.01,
                                     minDistance=30,
                                     blockSize=3)
                                     
    if prev_pts is None:
        return np.eye(2, 3, dtype=np.float32)

    curr_pts, status, err = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, prev_pts, None)
    
    idx = np.where(status==1)[0]
    prev_pts = prev_pts[idx]
    curr_pts = curr_pts[idx]
    
    if len(prev_pts) < 10:
        return np.eye(2, 3, dtype=np.float32)

    matriz_transformacion, inliers = cv2.estimateAffinePartial2D(curr_pts, prev_pts, method=cv2.RANSAC, ransacReprojThreshold=2.0)
    
    if matriz_transformacion is None:
        return np.eye(2, 3, dtype=np.float32)
        
    return matriz_transformacion

# ==========================================
# 2. TEMPLATE MATCHING (Inactivo)
# ==========================================
def alinear_con_plantilla(frame_actual, plantilla_gris, x_orig, y_orig):
    """
    Busca la plantilla_gris (la región estática que seleccionó el usuario)
    dentro del frame_actual y lo traslada para mantener esa región
    exactamente en las mismas coordenadas originales (x_orig, y_orig).
    """
    frame_gris = cv2.cvtColor(frame_actual, cv2.COLOR_BGR2GRAY)
    
    res = cv2.matchTemplate(frame_gris, plantilla_gris, cv2.TM_CCOEFF_NORMED)
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)
    
    dx = x_orig - max_loc[0]
    dy = y_orig - max_loc[1]
    
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    height, width = frame_actual.shape[:2]
    frame_alineado = cv2.warpAffine(frame_actual, M, (width, height), borderMode=cv2.BORDER_CONSTANT)
    
    return frame_alineado

# ==========================================
# 3. ECC (Enhanced Correlation Coefficient) (Inactivo)
# ==========================================
def calcular_matriz_transformacion_ecc(prev_gray, curr_gray, warp_mode=cv2.MOTION_AFFINE):
    """
    Calcula el movimiento relativo usando maximización del coeficiente de correlación.
    Es más robusto a cambios de iluminación corporales pero más lento.
    """
    warp_matrix = np.eye(2, 3, dtype=np.float32)
    number_of_iterations = 50
    termination_eps = 1e-3
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, number_of_iterations, termination_eps)
    
    try:
        _, warp_matrix = cv2.findTransformECC(prev_gray, curr_gray, warp_matrix, warp_mode, criteria)
    except cv2.error:
        # Si falla en converger, devolvemos la identidad
        return np.eye(2, 3, dtype=np.float32)
        
    return warp_matrix

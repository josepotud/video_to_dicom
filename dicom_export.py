import os
import glob
import numpy as np
from PIL import Image
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import generate_uid

def crear_dicom(carpeta_frames, carpeta_dicom, pixel_spacing=[1.0, 1.0], slice_thickness=1.0):
    """
    Convierte una serie de frames extraídos a un estudio DICOM con geometría 3D.
    """
    print("\n--- PASO 3: Generando volumen DICOM ---")
    os.makedirs(carpeta_dicom, exist_ok=True)
    archivos_png = sorted(glob.glob(os.path.join(carpeta_frames, "*.png")))
    
    if not archivos_png:
        print("No hay frames para procesar a DICOM.")
        return False
        
    study_uid = generate_uid()
    series_uid = generate_uid()

    target_size = None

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
    return True

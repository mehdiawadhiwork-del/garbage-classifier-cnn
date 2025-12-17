#!/usr/bin/env python3
"""
Classification de déchets en temps réel sur Raspberry Pi
Utilise le modèle TFLite quantifié en INT8
"""

import cv2
import numpy as np
from picamera2 import Picamera2
import tflite_runtime.interpreter as tflite
import time

# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = 'garbage_classifier_int8.tflite'
CLASSES_PATH = 'classes.txt'
IMG_SIZE = (128, 128)

# Couleurs pour l'affichage (BGR format)
COLORS = {
    'metal': (0, 215, 255),    # Orange
    'paper': (255, 255, 0),    # Cyan
    'plastic': (0, 255, 0)     # Vert
}

# ============================================================
# CHARGEMENT DU MODÈLE ET DES CLASSES
# ============================================================

print("🔄 Chargement du modèle TFLite...")
interpreter = tflite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

# Récupération des détails d'entrée/sortie
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Paramètres de quantification
input_scale, input_zero_point = input_details[0]['quantization']
output_scale, output_zero_point = output_details[0]['quantization']

print(f"✅ Modèle chargé!")
print(f"   Input: {input_details[0]['dtype']} {input_details[0]['shape']}")
print(f"   Output: {output_details[0]['dtype']} {output_details[0]['shape']}")

# Chargement des noms de classes
with open(CLASSES_PATH, 'r') as f:
    CLASSES = [line.strip() for line in f.readlines()]

print(f"✅ Classes chargées: {CLASSES}")

# ============================================================
# INITIALISATION DE LA CAMÉRA
# ============================================================

print("🔄 Initialisation de la caméra...")
picam2 = Picamera2()

# Configuration de la caméra
camera_config = picam2.create_preview_configuration(
    main={"size": (640, 480), "format": "RGB888"}
)
picam2.configure(camera_config)
picam2.start()

# Attendre que la caméra se stabilise
time.sleep(2)
print("✅ Caméra prête!")

# ============================================================
# FONCTION DE PRÉDICTION
# ============================================================

def predict_image(frame):
    """
    Effectue une prédiction sur une image
    
    Args:
        frame: Image numpy array (RGB)
    
    Returns:
        predicted_class (str): Nom de la classe prédite
        confidence (float): Confiance de la prédiction (0-1)
        inference_time (float): Temps d'inférence en ms
    """
    start_time = time.time()
    
    # 1. Prétraitement de l'image
    # Redimensionner à 128x128
    img = cv2.resize(frame, IMG_SIZE)
    
    # Normaliser (0-255 -> 0-1)
    img = img.astype(np.float32) / 255.0
    
    # Ajouter dimension batch
    img = np.expand_dims(img, axis=0)
    
    # 2. Quantification (float32 -> uint8)
    img_quantized = (img / input_scale + input_zero_point).astype(np.uint8)
    
    # 3. Inférence
    interpreter.set_tensor(input_details[0]['index'], img_quantized)
    interpreter.invoke()
    
    # 4. Récupération de la sortie
    output_quantized = interpreter.get_tensor(output_details[0]['index'])
    
    # 5. Déquantification (uint8 -> float32)
    output = (output_quantized.astype(np.float32) - output_zero_point) * output_scale
    
    # 6. Résultats
    predicted_class_idx = np.argmax(output[0])
    confidence = output[0][predicted_class_idx]
    
    inference_time = (time.time() - start_time) * 1000  # en ms
    
    return CLASSES[predicted_class_idx], confidence, inference_time

# ============================================================
# BOUCLE PRINCIPALE
# ============================================================

print("\n" + "="*60)
print("🚀 DÉMARRAGE DE LA CLASSIFICATION EN TEMPS RÉEL")
print("="*60)
print("Appuyez sur 'q' pour quitter")
print("Appuyez sur 's' pour sauvegarder une capture")
print("="*60 + "\n")

frame_count = 0
fps_start_time = time.time()
fps = 0

try:
    while True:
        # Capture d'image
        frame = picam2.capture_array()
        
        # Conversion RGB -> BGR pour OpenCV
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        
        # Prédiction
        predicted_class, confidence, inference_time = predict_image(frame)
        
        # Calcul du FPS
        frame_count += 1
        if frame_count % 10 == 0:
            fps = 10 / (time.time() - fps_start_time)
            fps_start_time = time.time()
        
        # ============================================================
        # AFFICHAGE DES RÉSULTATS
        # ============================================================
        
        display_frame = frame_bgr.copy()
        
        # Couleur selon la classe
        color = COLORS.get(predicted_class, (255, 255, 255))
        
        # Zone semi-transparente en haut
        overlay = display_frame.copy()
        cv2.rectangle(overlay, (0, 0), (640, 120), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, display_frame, 0.4, 0, display_frame)
        
        # Texte de prédiction
        cv2.putText(display_frame, f"Classe: {predicted_class.upper()}", 
                    (10, 35), cv2.FONT_HERSHEY_BOLD, 1.2, color, 3)
        
        # Barre de confiance
        bar_width = int(confidence * 400)
        cv2.rectangle(display_frame, (10, 50), (410, 70), (50, 50, 50), -1)
        cv2.rectangle(display_frame, (10, 50), (10 + bar_width, 70), color, -1)
        cv2.putText(display_frame, f"{confidence*100:.1f}%", 
                    (420, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Infos techniques
        cv2.putText(display_frame, f"Inference: {inference_time:.1f}ms", 
                    (10, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(display_frame, f"FPS: {fps:.1f}", 
                    (10, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Affichage
        cv2.imshow('Classification de dechets - Raspberry Pi', display_frame)
        
        # ============================================================
        # GESTION DES TOUCHES
        # ============================================================
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            print("\n👋 Arrêt du programme...")
            break
        
        elif key == ord('s'):
            # Sauvegarde de la capture
            filename = f"capture_{predicted_class}_{int(time.time())}.jpg"
            cv2.imwrite(filename, display_frame)
            print(f"📸 Capture sauvegardée: {filename}")

except KeyboardInterrupt:
    print("\n\n⚠️  Interruption par l'utilisateur")

finally:
    # Nettoyage
    print("🧹 Nettoyage...")
    picam2.stop()
    cv2.destroyAllWindows()
    print("✅ Programme terminé proprement")

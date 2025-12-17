#!/bin/bash
# Script d'installation pour Raspberry Pi 4
# Classification de déchets en temps réel

echo "=========================================="
echo "Installation - Classificateur de déchets"
echo "=========================================="

# Mise à jour du système
echo ""
echo "📦 Mise à jour du système..."
sudo apt-get update
sudo apt-get upgrade -y

# Installation des dépendances système
echo ""
echo "📦 Installation des dépendances système..."
sudo apt-get install -y python3-pip python3-opencv python3-numpy
sudo apt-get install -y libatlas-base-dev libopenblas-dev
sudo apt-get install -y python3-picamera2

# Installation de TensorFlow Lite Runtime
echo ""
echo "📦 Installation de TensorFlow Lite Runtime..."
pip3 install --upgrade pip
pip3 install tflite-runtime

# Installation d'OpenCV supplémentaire si nécessaire
echo ""
echo "📦 Installation d'OpenCV..."
pip3 install opencv-python

# Vérification de l'installation
echo ""
echo "=========================================="
echo "✅ Vérification de l'installation"
echo "=========================================="

python3 << EOF
import sys
print(f"Python version: {sys.version}")

try:
    import cv2
    print(f"✅ OpenCV: {cv2.__version__}")
except:
    print("❌ OpenCV non installé")

try:
    import numpy as np
    print(f"✅ NumPy: {np.__version__}")
except:
    print("❌ NumPy non installé")

try:
    import tflite_runtime.interpreter as tflite
    print("✅ TFLite Runtime installé")
except:
    print("❌ TFLite Runtime non installé")

try:
    from picamera2 import Picamera2
    print("✅ Picamera2 installé")
except:
    print("❌ Picamera2 non installé")
EOF

echo ""
echo "=========================================="
echo "📋 Instructions suivantes:"
echo "=========================================="
echo "1. Transférez les fichiers suivants sur votre Raspberry Pi:"
echo "   - garbage_classifier_int8.tflite"
echo "   - classes.txt"
echo "   - raspberry_pi_classifier.py"
echo ""
echo "2. Assurez-vous que la caméra est connectée et activée"
echo ""
echo "3. Exécutez le programme:"
echo "   python3 raspberry_pi_classifier.py"
echo ""
echo "=========================================="
echo "✅ Installation terminée!"
echo "=========================================="

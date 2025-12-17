#!/usr/bin/env python3
"""
Script de validation pour vérifier que tout est correctement installé
sur le Raspberry Pi avant la démonstration finale
"""

import sys

def test_imports():
    """Vérifie que tous les modules nécessaires sont installés"""
    print("\n" + "="*60)
    print("TEST 1: Vérification des imports")
    print("="*60)
    
    tests = {
        "NumPy": "numpy",
        "OpenCV": "cv2",
        "TFLite Runtime": "tflite_runtime.interpreter",
        "Picamera2": "picamera2",
    }
    
    all_ok = True
    
    for name, module in tests.items():
        try:
            exec(f"import {module}")
            print(f"✅ {name}: OK")
        except ImportError as e:
            print(f"❌ {name}: ERREUR - {e}")
            all_ok = False
    
    return all_ok

def test_files():
    """Vérifie que les fichiers nécessaires sont présents"""
    print("\n" + "="*60)
    print("TEST 2: Vérification des fichiers")
    print("="*60)
    
    import os
    
    files = {
        "Modèle TFLite": "garbage_classifier_int8.tflite",
        "Classes": "classes.txt",
        "Script principal": "raspberry_pi_classifier.py"
    }
    
    all_ok = True
    
    for name, filename in files.items():
        if os.path.exists(filename):
            size = os.path.getsize(filename)
            print(f"✅ {name}: OK ({size/1024:.1f} KB)")
        else:
            print(f"❌ {name}: FICHIER MANQUANT ({filename})")
            all_ok = False
    
    return all_ok

def test_model():
    """Vérifie que le modèle peut être chargé"""
    print("\n" + "="*60)
    print("TEST 3: Chargement du modèle")
    print("="*60)
    
    try:
        import tflite_runtime.interpreter as tflite
        
        interpreter = tflite.Interpreter(model_path='garbage_classifier_int8.tflite')
        interpreter.allocate_tensors()
        
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        
        print(f"✅ Modèle chargé avec succès")
        print(f"   Input shape: {input_details[0]['shape']}")
        print(f"   Input dtype: {input_details[0]['dtype']}")
        print(f"   Output shape: {output_details[0]['shape']}")
        print(f"   Output dtype: {output_details[0]['dtype']}")
        
        # Vérifier la quantification
        input_scale, input_zero_point = input_details[0]['quantization']
        output_scale, output_zero_point = output_details[0]['quantization']
        
        if input_details[0]['dtype'] == 'uint8' and output_details[0]['dtype'] == 'uint8':
            print(f"✅ Quantification INT8 confirmée")
            print(f"   Input quantization: scale={input_scale}, zero_point={input_zero_point}")
            print(f"   Output quantization: scale={output_scale}, zero_point={output_zero_point}")
        else:
            print(f"⚠️  Attention: Le modèle n'est pas en INT8!")
            return False
        
        return True
        
    except Exception as e:
        print(f"❌ Erreur lors du chargement: {e}")
        return False

def test_camera():
    """Vérifie que la caméra est accessible"""
    print("\n" + "="*60)
    print("TEST 4: Vérification de la caméra")
    print("="*60)
    
    try:
        from picamera2 import Picamera2
        import time
        
        print("🔄 Initialisation de la caméra...")
        picam2 = Picamera2()
        
        camera_config = picam2.create_preview_configuration(
            main={"size": (640, 480), "format": "RGB888"}
        )
        picam2.configure(camera_config)
        picam2.start()
        
        print("✅ Caméra initialisée")
        
        # Test de capture
        print("🔄 Test de capture d'image...")
        time.sleep(1)
        frame = picam2.capture_array()
        
        print(f"✅ Image capturée: shape={frame.shape}, dtype={frame.dtype}")
        
        picam2.stop()
        print("✅ Caméra arrêtée proprement")
        
        return True
        
    except Exception as e:
        print(f"❌ Erreur avec la caméra: {e}")
        print("\n💡 Solutions:")
        print("   1. Vérifiez le branchement du câble")
        print("   2. Activez la caméra: sudo raspi-config → Interface Options → Camera")
        print("   3. Redémarrez: sudo reboot")
        return False

def test_inference():
    """Test d'inférence complète avec une image aléatoire"""
    print("\n" + "="*60)
    print("TEST 5: Test d'inférence")
    print("="*60)
    
    try:
        import numpy as np
        import tflite_runtime.interpreter as tflite
        import time
        
        # Charger le modèle
        interpreter = tflite.Interpreter(model_path='garbage_classifier_int8.tflite')
        interpreter.allocate_tensors()
        
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        
        input_scale, input_zero_point = input_details[0]['quantization']
        output_scale, output_zero_point = output_details[0]['quantization']
        
        # Créer une image de test (bruit aléatoire)
        test_image = np.random.rand(1, 128, 128, 3).astype(np.float32)
        
        # Quantifier
        test_image_quant = (test_image / input_scale + input_zero_point).astype(np.uint8)
        
        # Inférence
        print("🔄 Exécution de l'inférence...")
        start = time.time()
        interpreter.set_tensor(input_details[0]['index'], test_image_quant)
        interpreter.invoke()
        inference_time = (time.time() - start) * 1000
        
        # Récupérer la sortie
        output_quant = interpreter.get_tensor(output_details[0]['index'])
        output = (output_quant.astype(np.float32) - output_zero_point) * output_scale
        
        print(f"✅ Inférence réussie en {inference_time:.2f} ms")
        print(f"   Output shape: {output.shape}")
        print(f"   Prédiction (brut): {output[0]}")
        
        # Charger les classes
        with open('classes.txt', 'r') as f:
            classes = [line.strip() for line in f.readlines()]
        
        pred_class = np.argmax(output[0])
        confidence = output[0][pred_class]
        
        print(f"   Classe prédite: {classes[pred_class]} (confiance: {confidence:.2f})")
        
        # Vérifier les performances
        if inference_time > 200:
            print(f"⚠️  Attention: Inférence lente ({inference_time:.2f} ms)")
            print("   Cible: < 150 ms pour une bonne expérience temps réel")
        else:
            print(f"✅ Performance excellente!")
        
        return True
        
    except Exception as e:
        print(f"❌ Erreur lors de l'inférence: {e}")
        return False

def main():
    """Fonction principale"""
    print("\n" + "="*60)
    print("🧪 VALIDATION DU SYSTÈME - CLASSIFICATEUR DE DÉCHETS")
    print("="*60)
    
    results = []
    
    # Exécuter tous les tests
    results.append(("Imports", test_imports()))
    results.append(("Fichiers", test_files()))
    results.append(("Modèle", test_model()))
    results.append(("Caméra", test_camera()))
    results.append(("Inférence", test_inference()))
    
    # Résumé
    print("\n" + "="*60)
    print("📊 RÉSUMÉ DES TESTS")
    print("="*60)
    
    all_passed = True
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{test_name:15s}: {status}")
        if not result:
            all_passed = False
    
    print("="*60)
    
    if all_passed:
        print("\n🎉 TOUS LES TESTS SONT PASSÉS!")
        print("✅ Votre système est prêt pour la démonstration")
        print("\n🚀 Pour lancer le classificateur:")
        print("   python3 raspberry_pi_classifier.py")
    else:
        print("\n⚠️  CERTAINS TESTS ONT ÉCHOUÉ")
        print("❌ Veuillez corriger les problèmes avant la démonstration")
        print("\n📖 Consultez le README.md pour les solutions")
    
    print("\n" + "="*60)
    
    return 0 if all_passed else 1

if __name__ == "__main__":
    sys.exit(main())

# Documentation Technique - Version Finale

## 1. Architecture de l'Application

L'application est conçue selon le patron d'architecture **Modèle-Vue-Contrôleur (MVC)**.

*   **Modèle (`model.py`):** Contient le cœur de la logique de traitement. Il est responsable du pré-entraînement du réseau de neurones, de la génération de clés, du chiffrement/déchiffrement vidéo, et du calcul des métriques de performance.
*   **Vue (`view.py`):** Responsable de l'interface utilisateur (GUI) construite avec PyQt5. Elle affiche les flux vidéo, les graphiques de performance, les métriques et le statut de l'application.
*   **Contrôleur (`controller.py`):** Orchestre l'application. Il gère les actions de l'utilisateur, pilote le modèle à travers un thread séparé pour ne pas bloquer l'interface, et met à jour la vue avec les résultats.

## 2. Processus de Chiffrement : Approche par Pré-entraînement

Pour garantir une stabilité et une performance maximales, le système n'utilise pas un apprentissage en ligne, mais une approche professionnelle en 3 phases :

1.  **Phase 1 : Analyse et Extraction des Caractéristiques :** L'application parcourt la vidéo une première fois pour extraire un vecteur de caractéristiques (basé sur les transformées de Fourier et de Riesz) pour chaque image.
2.  **Phase 2 : Pré-entraînement du Modèle :** Le réseau de neurones est entraîné sur l'ensemble des caractéristiques collectées. L'entraînement est effectué par **mini-lots** et utilise l'optimiseur **Adam** pour une convergence stable et efficace. Cela permet au modèle d'apprendre une représentation globale et robuste de toute la vidéo.
3.  **Phase 3 : Génération de Clé et Chiffrement :** Une fois le modèle stable, la vidéo est parcourue une seconde fois. Pour chaque image, le modèle génère une clé de chiffrement déterministe et parfaite, qui est utilisée pour chiffrer l'image via une opération XOR.

## 3. Description des Modules et Composants Clés

*   **`main.py`**: Point d'entrée qui lance l'application.
*   **`model.py`**:
    *   `NeuralNetwork`: Le réseau de neurones profond, implémenté en NumPy. Contient les couches `Dense` et `LeakyReLU`.
    *   `Dense`: Couche de neurones avec initialisation de **He** et optimiseur **Adam** intégré, incluant le **Gradient Clipping** pour une stabilité absolue.
    *   `VideoProcessor`: Classe principale qui orchestre le processus de chiffrement et de déchiffrement en 3 phases.
*   **`view.py`**:
    *   `AppView`: La fenêtre principale de l'application, incluant la barre latérale et les panneaux d'affichage.
*   **`controller.py`**:
    *   `Controller`: Gère la logique de l'interface, la sélection des fichiers et le lancement des opérations.
    *   `ProcessingThread`: Exécute les opérations lourdes (chiffrement/déchiffrement) dans un thread d'arrière-plan pour garantir une interface utilisateur réactive.

## 4. Métriques de Performance

*   **PSNR (Peak Signal-to-Noise Ratio):** Mesure la qualité de la reconstruction. Une valeur très élevée (supérieure à 48 dB, souvent "inf") indique une reconstruction parfaite.
*   **SSIM (Structural Similarity Index):** Mesure la similarité structurelle. Une valeur de 1.0 indique une similarité parfaite.
*   **Entropie:** Mesure le chaos dans l'image chiffrée. Une entropie élevée est souhaitable.
*   **Corrélation:** Mesure la corrélation des pixels. Une corrélation proche de 0 dans l'image chiffrée est souhaitable.
*   **VIF (Visual Information Fidelity):** Une estimation de la fidélité de l'information visuelle, basée sur le PSNR et le SSIM.
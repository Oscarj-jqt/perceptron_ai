# Notes sur l'Intelligence Artificielle

---

## 1. Le Perceptron

- **Inventeur** : Frank Rosenblatt (psychologue américain, 1958)
- **Concept** : Ancêtre des réseaux de neurones, modèle linéaire simple.
- **Entraînement** :  
  - Fonction `fit` pour ajuster le vecteur des poids (`w`) sur plusieurs époques.
  - Après entraînement, le modèle peut prédire la classe d'un échantillon.
- **Principe** :  
  - On compare les prédictions du modèle aux vraies classes pour évaluer la performance.

---

## 2. Réseaux de Neurones & Deep Learning

- **Définition** :  
  Ensemble de neurones organisés en réseau, entraînés pour reconnaître des motifs dans les données.
- **Modèle** :  
  À l'issue de l'entraînement, le modèle estime la probabilité d'appartenance à chaque catégorie (ex : oiseau, voiture, avion).
- **Flux de données** :  
  - **Entrée** : Image ou données brutes.
  - **Analyse** : Le réseau traite l'information.
  - **Sortie** : Résultat le plus probable (classe).
- **Flatten** :  
  Transformation des données de 2D (matrice) à 1D (vecteur) pour les couches denses.

---

## 3. Outils et Bibliothèques

- **TensorFlow / Keras** : Création et entraînement de réseaux de neurones.
- **Matplotlib** : Visualisation des données et des résultats.
- **NumPy** : Manipulation efficace des tableaux de données.
- **Scikit-learn** : Métriques et outils d'évaluation.

---

## 4. Étapes d'un Projet de Classification Supervisée

1. **Importer les bibliothèques nécessaires**
2. **Charger et explorer les données** (visualiser quelques exemples)
3. **Prétraiter les données** (normalisation, éventuellement augmentation)
4. **Construire le modèle** (définir l'architecture du réseau)
5. **Compiler le modèle** (choix de l'optimiseur, fonction de perte, métriques)
6. **Entraîner le modèle** (fit sur les données d'entraînement, validation)
7. **Évaluer le modèle** (précision, courbes d'apprentissage, matrice de confusion)
8. **Interpréter et améliorer** (ajuster l'architecture, les hyperparamètres, etc.)

---

## 5. Bonnes Pratiques

- Visualiser les données avant d'entraîner
- Normaliser les entrées pour faciliter l'apprentissage
- Surveiller la performance sur un jeu de validation pour éviter le sur-apprentissage
- Utiliser des courbes d'apprentissage pour détecter les problèmes
- Interpréter la matrice de confusion pour comprendre les erreurs du modèle
- Commencer simple, complexifier si besoin

---

## 6. Principe Transférable

Ce workflow est applicable à tout problème de classification supervisée :
- **Images**
- **Texte**
- **Son**
- **Données tabulaires**

Le deep learning permet d'automatiser la reconnaissance de motifs dans des données variées.
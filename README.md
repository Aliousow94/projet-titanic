# 🚢 Projet Titanic — Classification Machine Learning

## 📌 Description

Ce projet consiste à développer un modèle de Machine Learning capable de prédire si un passager du Titanic a survécu ou non à partir de différentes caractéristiques.

L'objectif est de mettre en pratique les principales étapes d'un projet de Science des Données : exploration des données, prétraitement, entraînement de plusieurs modèles, comparaison des performances, optimisation et sauvegarde du modèle final.

## 🎯 Objectif

Prédire la variable `survived` :

* `0` : passager décédé
* `1` : passager survivant

## 📂 Structure du projet

```text
projet_titanic/
│
├── data/
│   └── titanic.csv
│
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_Preprocessing.ipynb
│   └── 03_Modelisation.ipynb
│
├── src/
│   ├── preprocessing.py
│   └── model.py
│
├── models/
│   └── logistic_regression_final.pkl
│
├── results/
│   └── figures/
│
├── .gitignore
├── README.md
└── requirements.txt
```

## 🔎 Étapes du projet

### 1. Analyse exploratoire

L'analyse exploratoire a permis de :

* examiner la structure du dataset ;
* identifier les valeurs manquantes ;
* analyser les distributions des variables ;
* étudier les relations entre les variables et la survie ;
* détecter les valeurs atypiques.

### 2. Prétraitement

Les principales opérations réalisées sont :

* suppression des variables redondantes ou présentant un risque de fuite de données ;
* traitement des valeurs manquantes ;
* détection et traitement des outliers avec la méthode IQR ;
* encodage des variables catégorielles avec One-Hot Encoding ;
* standardisation des variables numériques ;
* séparation des données en ensembles d'entraînement et de test.

### 3. Modélisation

Plusieurs modèles de classification ont été testés :

* Régression Logistique ;
* KNN ;
* Arbre de Décision ;
* Random Forest ;
* SVM.

### 4. Optimisation

La Régression Logistique a été retenue comme modèle final.

Une recherche d'hyperparamètres avec `GridSearchCV` et une validation croisée à 5 plis ont été utilisées afin de rechercher une meilleure configuration du modèle.

## 📊 Résultats

| Modèle              | Accuracy | F1-score classe 1 |
| ------------------- | -------: | ----------------: |
| Logistic Regression | **0.84** |          **0.78** |
| KNN                 |     0.83 |              0.77 |
| Decision Tree       |     0.82 |              0.76 |
| Random Forest       |     0.82 |              0.74 |
| SVM                 |     0.83 |              0.75 |

La **Régression Logistique** obtient les meilleures performances parmi les modèles testés.

### Résultat final

* Accuracy : **84 %**
* Precision classe 1 : **81 %**
* Recall classe 1 : **75 %**
* F1-score classe 1 : **78 %**

## 🛠️ Technologies utilisées

* Python 3.12
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn
* Jupyter Notebook
* VS Code

## ▶️ Installation

Cloner le projet :

```bash
git clone https://github.com/VOTRE_USERNAME/projet-titanic.git
```

Accéder au projet :

```bash
cd projet-titanic
```

Créer l'environnement virtuel :

```bash
python -m venv .venv
```

Activer l'environnement sous Windows :

```powershell
.\.venv\Scripts\Activate.ps1
```

Installer les dépendances :

```bash
pip install -r requirements.txt
```

## 🚀 Utilisation

Les notebooks sont organisés dans l'ordre suivant :

1. `01_EDA.ipynb` — Analyse exploratoire
2. `02_Preprocessing.ipynb` — Prétraitement des données
3. `03_Modelisation.ipynb` — Modélisation et évaluation

## 📌 Conclusion

Ce projet a permis de mettre en pratique un workflow complet de Machine Learning, depuis l'analyse des données jusqu'à l'optimisation et la sauvegarde du modèle final.

Le modèle retenu est une **Régression Logistique**, avec une accuracy de **84 %** sur l'ensemble de test.

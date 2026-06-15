# 🧪 Prédiction de propriétés moléculaires par Graph Neural Networks (QM9)

> Prédiction du **gap HOMO–LUMO** de molécules organiques à partir de leur structure, à l'aide de réseaux de neurones sur graphes (GNN). Reproduction modernisée et enrichie du chapitre QM9 de [*Deep Learning for Molecules & Materials*](https://dmol.pub/applied/QM9.html).

<p align="left">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-blue">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-Geometric-ee4c2c">
  <img alt="License" src="https://img.shields.io/badge/License-MIT-green">
  <img alt="Status" src="https://img.shields.io/badge/Status-Complete-success">
</p>

---

## 📖 Table des matières

- [Contexte & motivation](#-contexte--motivation)
- [Aperçu du projet](#-aperçu-du-projet)
- [Résultats](#-résultats)
- [Le jeu de données QM9](#-le-jeu-de-données-qm9)
- [Approche & méthodes](#-approche--méthodes)
- [Interprétabilité](#-interprétabilité)
- [Structure du dépôt](#-structure-du-dépôt)
- [Installation](#-installation)
- [Utilisation](#-utilisation)
- [Pistes d'amélioration](#-pistes-damélioration)
- [Références](#-références)
- [Licence](#-licence)

---

## 🎯 Contexte & motivation

Le **gap HOMO–LUMO** est l'écart d'énergie entre la dernière orbitale occupée (HOMO) et la première orbitale vacante (LUMO) d'une molécule. C'est une propriété électronique fondamentale qui gouverne la **réactivité chimique**, la **conductivité** et les **propriétés optiques** d'un composé. Le calculer rigoureusement passe par des méthodes de chimie quantique (DFT) coûteuses en temps de calcul.

L'objectif de ce projet est d'entraîner un **modèle d'apprentissage automatique** capable de **prédire cette propriété directement à partir de la structure moléculaire**, sans simulation quantique — une approche au cœur de la découverte de matériaux et de médicaments assistée par IA.

Les molécules se prêtent naturellement à une représentation en **graphes** (atomes = nœuds, liaisons = arêtes). Les **Graph Neural Networks (GNN)** sont donc l'outil de choix : contrairement à un réseau classique, ils exploitent explicitement la **structure** de la molécule.

> 💡 Ce projet modernise le chapitre QM9 de *dmol.pub* — qui implémente un GNN « à la main » en JAX — en le réécrivant avec **PyTorch Geometric** : code plus clair, batching automatique, et ajout d'une **comparaison rigoureuse de modèles** ainsi que d'une **analyse d'interprétabilité**.

---

## 🔍 Aperçu du projet

Ce projet compare **trois approches** de difficulté croissante pour la prédiction du gap HOMO–LUMO :

| Modèle | Type | Exploite la structure ? |
|---|---|---|
| **Baseline linéaire** | Régression sur le comptage d'atomes | ❌ Non |
| **GCN** | Graph Convolutional Network | ✅ Oui |
| **GIN** | Graph Isomorphism Network | ✅ Oui (plus expressif) |

La baseline ne « voit » que la composition chimique (combien de C, H, O, N, F). Les deux GNN exploitent en plus les **liaisons et le voisinage** de chaque atome. La comparaison permet de **quantifier l'apport de l'information structurelle**.

Le projet couvre l'ensemble du pipeline :

1. **Chargement & exploration** du jeu QM9
2. **Analyse exploratoire** (composition, distribution de la cible)
3. **Entraînement** des trois modèles avec normalisation et early-stopping
4. **Évaluation comparative** rigoureuse (MAE, RMSE, R²)
5. **Interprétation** des prédictions (importance des atomes) avec validation chimique

---

## 📊 Résultats

Évaluation sur un jeu de test indépendant (3 000 molécules), cible = **gap HOMO–LUMO (eV)**.

| Modèle | MAE ↓ | RMSE ↓ | R² ↑ | Gain MAE vs baseline |
|---|:---:|:---:|:---:|:---:|
| Baseline (linéaire) | 0.8223 | 0.9929 | 0.4208 | — |
| GCN | 0.4442 | 0.5939 | 0.7928 | **+46 %** |
| **GIN** 🏆 | **0.2948** | **0.3931** | **0.9092** | **+64 %** |

**Conclusions principales :**

- ✅ Les deux GNN **battent largement la baseline** → l'information structurelle (les liaisons) est bien déterminante, pas seulement la composition atomique.
- 🏆 **GIN surpasse GCN** (MAE 0.295 vs 0.444 eV), conformément à sa plus grande expressivité théorique pour distinguer les structures de graphes.
- 📈 Avec un **R² de 0.91**, GIN explique plus de 90 % de la variance de la propriété cible.

> ℹ️ Modèles entraînés sur un sous-ensemble de 15 000 molécules pour la rapidité. Augmenter `N_TRAIN` et le nombre d'époques améliore encore les performances.

---

## 🧬 Le jeu de données QM9

[**QM9**](http://quantum-machine.org/datasets/) est un jeu de référence en chimie computationnelle :

- **~131 000 petites molécules organiques** (≤ 9 atomes lourds parmi C, H, O, N, F)
- **19 propriétés quantiques** par molécule, calculées par DFT (B3LYP/6-31G(2df,p))
- Chaque molécule fournie avec ses **coordonnées 3D** et sa structure 2D

Représentation sous forme de graphe dans PyTorch Geometric :

| Attribut | Forme | Description |
|---|---|---|
| `x` | `[N, 11]` | Features par atome (type, numéro atomique, hybridation, aromaticité, H liés) |
| `edge_index` | `[2, E]` | Connectivité (liaisons, format COO bidirectionnel) |
| `edge_attr` | `[E, 4]` | Type de liaison one-hot (simple, double, triple, aromatique) |
| `pos` | `[N, 3]` | Coordonnées 3D (Å) |
| `z` | `[N]` | Numéros atomiques |
| `y` | `[1, 19]` | Les 19 propriétés cibles |

> Le jeu se télécharge **automatiquement** au premier lancement via PyTorch Geometric (~150 Mo, mis en cache ensuite).

---

## ⚙️ Approche & méthodes

### Préparation des données
- Découpage **train / validation / test**
- **Normalisation (z-score)** de la cible avec les statistiques du **train uniquement** (pas de fuite de données)
- Reconversion en unités physiques (eV) au moment de l'évaluation

### Architecture des GNN
Les deux GNN partagent le même squelette :

```
Atomes → [Message Passing × 3] → Pooling global (moyenne) → MLP → Prédiction
```

1. **Message passing** : chaque atome agrège l'information de ses voisins (3 couches → propagation dans toute la molécule)
2. **Pooling** (`global_mean_pool`) : agrégation en un vecteur unique par molécule
3. **Readout** (MLP) : projection vers la valeur prédite

**Différence GCN vs GIN** : GCN agrège par moyenne pondérée (normalisée par le degré) ; GIN agrège par somme + MLP, ce qui le rend théoriquement plus expressif pour distinguer des structures différentes.

### Entraînement
- Optimiseur **Adam**, perte **MSE** sur la cible normalisée
- **Sélection du meilleur modèle** sur la validation (early-stopping implicite)
- Graines aléatoires fixées pour la **reproductibilité**

### Évaluation
- Trois métriques complémentaires : **MAE** (interprétable), **RMSE** (pénalise les grosses erreurs), **R²** (variance expliquée)
- **Graphiques de parité** (prédit vs réel) côte à côte
- **Analyse des résidus** du meilleur modèle

---

## 🔬 Interprétabilité

Au-delà de la performance, le projet **analyse ce que le modèle a appris** via deux méthodes complémentaires :

| Méthode | Principe |
|---|---|
| **Saliency (gradient)** | Sensibilité de la prédiction à de petites variations des features de chaque atome |
| **Occlusion atomique** | Variation de la prédiction lorsqu'on « masque » chaque atome |

Les importances sont ensuite **colorées directement sur la molécule** (carte de chaleur RDKit), puis **validées chimiquement** : on vérifie que le modèle s'appuie sur des atomes pertinents (hétéroatomes O/N/F et systèmes π conjugués), qui sont effectivement les principaux déterminants du gap HOMO–LUMO.

> ✅ Les deux méthodes convergent vers les mêmes atomes influents, ce qui confirme la robustesse de l'explication.

---

## 📁 Structure du dépôt

```text
gnn-qm9/
├── README.md                   # Ce fichier
├── requirements.txt            # Dépendances épinglées
├──  GNN_QM9_project.ipynb   # Notebook principal (tout-en-un)
├── metrics.csv             # Tableau des métriques

## 🚀 Installation

```bash
# Cloner le dépôt
git clone https://github.com/<votre-utilisateur>/gnn-qm9.git
cd gnn-qm9

# (Optionnel) créer un environnement virtuel
python -m venv venv
source venv/bin/activate        # Windows : venv\Scripts\activate

# Installer les dépendances
pip install -r requirements.txt
```

**Dépendances principales :** `torch`, `torch_geometric`, `rdkit`, `scikit-learn`, `matplotlib`, `seaborn`, `networkx`, `pandas`.

---

## ▶️ Utilisation

### Option 1 — Google Colab (recommandé)
Ouvrir le notebook dans Colab, activer le GPU (*Runtime → Change runtime type → GPU*), puis exécuter les cellules dans l'ordre.

### Option 2 — En local
```bash
jupyter notebook notebooks/GNN_QM9_project.ipynb
```

Le jeu QM9 se télécharge automatiquement au premier lancement. Le notebook est conçu pour être exécuté **du début à la fin**, chaque partie étant clairement délimitée.

> ⚙️ Pour changer la propriété prédite, modifier la variable `TARGET` (ex. `TARGET = 0` pour le moment dipolaire).

---

## 💡 Pistes d'amélioration

- 📈 **Plus de données / d'époques** — augmenter `N_TRAIN` et `EPOCHS` pour de meilleures performances
- 🧊 **Modèle 3D géométrique** — intégrer `SchNet` (utilise les coordonnées 3D) pour approcher la « précision chimique »
- 🎯 **Multi-tâches** — prédire plusieurs propriétés simultanément
- 🔍 **Explicabilité avancée** — `GNNExplainer` ou Integrated Gradients (Captum)
- ⚗️ **Autres jeux de données** — étendre à des molécules plus grandes (QM7, MD17…)

---

## 📚 Références

- **Concept original** : [*Deep Learning for Molecules & Materials* — chapitre QM9](https://dmol.pub/applied/QM9.html)
- **Bibliothèque** : [PyTorch Geometric](https://pytorch-geometric.readthedocs.io)
- **Jeu de données** : Ramakrishnan, R., Dral, P. O., Rupp, M., & von Lilienfeld, O. A. (2014). *Quantum chemistry structures and properties of 134 kilo molecules*. **Scientific Data**, 1, 140022.
- **GCN** : Kipf & Welling (2017), *Semi-Supervised Classification with Graph Convolutional Networks*
- **GIN** : Xu et al. (2019), *How Powerful are Graph Neural Networks?*

---

## 📄 Licence

Ce projet est distribué sous licence **MIT**. Voir le fichier `LICENSE` pour plus de détails.

---

<p align="center">
  <i>Projet réalisé dans un but pédagogique — apprentissage des GNN appliqués à la chimie computationnelle.</i>
</p>

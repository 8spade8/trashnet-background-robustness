# Projet IDS5 — Computer Vision et Deep Learning

## I. Objectif du projet

L'objectif de ce projet est de réaliser un projet complet appliquant les techniques de vision par ordinateur et l’apprentissage profond, depuis la sélection et la préparation des données jusqu'à l'évaluation expérimentale, et à la rédaction d'un rapport scientifique (journal ou conférence).

Chaque groupe d’étudiants (entre 4 et 5 max) choisit librement un sujet parmi les six sujets proposés.

---

## II. Tâches à réaliser

Ce projet peut être divisé en quatre parties, communes à tous les sujets, puis adaptées au sujet choisi.

### 1. Cadrage, collecte et préparation des données
- Étudier la littérature scientifique récente et définir précisément la problématique, les objectifs et les contributions attendues.
- Utiliser au moins un dataset public gratuit, vérifier et comparer les résultats obtenus dans la littérature.
- Préparer les données : nettoyage, exploration, répartition entraînement/validation/test sans fuite de données et prétraitement adapté.

### 2. Conception de l’approche et protocole expérimental
- Analyser les limites des travaux existants et en déduire l’axe de contribution retenu.
- Sélectionner les architectures candidates et la baseline, en justifiant ces choix par la littérature et les contraintes du sujet (taille des données, ressources de calcul).
- Établir une baseline, puis entraîner et comparer au moins deux approches ou architectures lorsque cela est pertinent.
- Définir le protocole expérimental avant de lancer les entraînements : métriques, découpage des données, validation croisée éventuelle, hyperparamètres à explorer, expériences d’ablation prévues et graines aléatoires.

### 3. Évaluation et analyse
- Évaluer les résultats avec des métriques adaptées à la tâche et analyser les erreurs, les cas difficiles et les limites.
- Proposer une amélioration ou une analyse originale : robustesse, explicabilité, réduction du coût de calcul, traitement du déséquilibre ou généralisation.
- **Ne pas présenter une simple application d'un modèle pré-entraîné comme une contribution scientifique suffisante.**

### 4. Démonstration et documentation
- Construire une démonstration (interface, prototype ou vidéo) adaptée au sujet.
- Documenter le code et fournir les instructions de reproduction.

---

## III. Livrables

1. **Article scientifique bien structuré** : Abstract, introduction et problématique, travaux connexes (état de l’art et jeu de données), méthodologie, protocole expérimental, résultats, discussion, conclusion et perspectives, références bibliographiques.
2. **Code source (publié sur Git)** organisé et documenté, avec les instructions de reproduction et les résultats.
3. **Une démonstration** du prototype réalisé.
4. **Présentation orale**.

---

## IV. Deadline

- **Soumission des fichiers** (lien de code source, article, démo) sur Classroom : **08/12 (minuit)**
- **Soutenance et évaluation présentiel** : **10/12**

---

## V. Évaluation

Ce projet est pris en compte dans l’évaluation du **TP du module Deep Learning** et du **DS du module Computer Vision**.

---

## Liste des sujets

### Sujet 1 : Détection des dégradations routières — *“Deep Learning-Based Road Damage Detection and Severity Assessment Using Computer Vision”*

- **Problématique** : Détecter automatiquement les nids-de-poule, fissures et autres dégradations visibles sur des images de routes, puis étudier la possibilité de classer leur type ou leur gravité.
- **Travail à réaliser** :
  - Explorer le dataset et comprendre les classes d’annotations ; vérifier l’équilibre entre classes et la qualité des boîtes englobantes.
  - Préparer les images et annotations pour une tâche de détection d’objets.
  - Entraîner un modèle de référence, par exemple YOLO, puis le comparer à une autre configuration ou architecture adaptée.
  - Mesurer la performance avec mAP, précision, rappel et F1-score ; mesurer aussi le temps d’inférence.
  - Étudier les petits défauts, les changements d’éclairage, les ombres et les différences entre environnements routiers.
  - Tester une amélioration : augmentation ciblée des données, résolution d’image, pondération des classes ou modèle léger.
  - Construire une démonstration qui affiche les défauts détectés et leur catégorie.
- **Datasets publics gratuits à examiner** :
  - RDD2022 : https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547
  - RDD2020 (ressource complémentaire) : https://github.com/sekilab/RoadDamageDetector
- **Évaluation** : mAP@0.5 et/ou mAP@0.5:0.95, précision, rappel, F1-score, latence d’inférence.
- **Piste de contribution scientifique** : Améliorer la détection des défauts de petite taille ou la robustesse sur des routes et conditions différentes. Une validation sur un pays ou un environnement non utilisé à l’entraînement peut renforcer l’étude.
- **Applications** : Maintenance prédictive des infrastructures, inspection routière et villes intelligentes.
- **Références scientifiques récentes à étudier** :
  - Li, Y., Yin, C., Lei, Y., Zhang, J. et Yan, Y. (2024). *RDD-YOLO: Road Damage Detection Algorithm Based on Improved You Only Look Once Version 8*. Applied Sciences, 2024.
  - Chen, J., Yu, X., Li, Q., Wang, W. et He, B.-G. (2024). *LAG-YOLO: Efficient road damage detector via lightweight attention ghost module*. Journal of Intelligent Construction, 2(1), 9180032. https://doi.org/10.26599/JIC.2023.9180032
  - Wan, F., Sun, C., He, H., Lei, G., Xu, L. et Xiao, T. (2022). *YOLO-LRDD: a lightweight method for road damage detection based on improved YOLOv5s*. EURASIP Journal on Advances in Signal Processing, 2022(1), 1–18. https://doi.org/10.1186/s13634-022-00931-x

---

### Sujet 2 : Classification des maladies des plantes à partir d’images — *“Robust Plant Disease Detection Using Transfer Learning and Explainable Deep Learning”*

- **Problématique** : Identifier des maladies végétales à partir de photographies de feuilles et étudier si le modèle reste fiable lorsque les images sont prises dans des conditions réelles.
- **Travail à réaliser** :
  - Analyser les classes et les conditions de prise de vue du dataset ; rechercher les biais possibles entre arrière-plan et maladie.
  - Mettre en place un prétraitement et une stratégie de séparation des données évitant les doublons entre entraînement et test.
  - Entraîner un CNN de référence et comparer plusieurs modèles de transfert d’apprentissage, par exemple ResNet et EfficientNet.
  - Évaluer les résultats avec précision, rappel, F1-score macro et matrice de confusion.
  - Utiliser Grad-CAM ou une méthode comparable pour visualiser les régions qui influencent la prédiction.
  - Étudier la robustesse aux changements de luminosité, de fond et de qualité d’image ; si possible, tester sur un dataset externe.
  - Développer une interface permettant de charger une image et d’afficher la classe prédite, la confiance et une visualisation explicative.
- **Datasets publics gratuits à examiner** :
  - PlantVillage : https://www.kaggle.com/datasets/emmarex/plantdisease
  - PlantDoc : https://github.com/pratikkayal/PlantDoc-Dataset
- **Évaluation** : Accuracy, précision/rappel/F1 macro, matrice de confusion, calibration et performance sur des images externes si disponibles.
- **Piste de contribution scientifique** : Améliorer la généralisation aux photos en conditions réelles, traiter le déséquilibre des classes ou associer classification et explicabilité.
- **Applications** : Agriculture de précision et aide à l’observation des cultures. Le système ne remplace pas l’expertise agronomique.
- **Références scientifiques récentes à étudier** :
  - Krishna, M. S., Machado, P., Otuka, R. I., Yahaya, S. W., Neves dos Santos, F. et Ihianle, I. K. (2025). *Plant Leaf Disease Detection Using Deep Learning: A Multi-Dataset Approach*. J, 8(1), 4. https://doi.org/10.3390/j8010004
  - Kumar, D., Ishak, M. K. et Maruzuki, M. I. F. (2022). *EfficientNet based Convolutional Neural Network for Visual Plant Disease Detection*. IEEE, 2022.
  - Atila, Ü., Uçar, M., Akyol, K. et Uçar, E. (2021). *Plant leaf disease classification using EfficientNet deep learning model*. Ecological Informatics, 61, 101182.

---

### Sujet 3 : Tri intelligent des déchets par Computer Vision — *“An Efficient Deep Learning Framework for Waste Classification and Intelligent Recycling”*

- **Problématique** : Reconnaître les catégories de déchets dans des images afin de faciliter leur tri et leur valorisation.
- **Travail à réaliser** :
  - Choisir une tâche bien délimitée : classification d’une image contenant un déchet ou détection de plusieurs déchets dans une scène.
  - Explorer les classes, les annotations et les limites des données ; mettre en place un prétraitement reproductible.
  - Comparer un modèle de classification léger, tel que MobileNet, à un modèle plus puissant ; pour la détection, étudier YOLO.
  - Évaluer les erreurs entre catégories visuellement proches et analyser l’effet des arrière-plans complexes.
  - Étudier la compression, la quantification ou le coût d’inférence pour envisager un déploiement sur matériel limité.
  - Tester une amélioration, par exemple une augmentation adaptée, une stratégie de rééquilibrage ou une approche de détection en contexte.
  - Créer un prototype qui classe ou localise les déchets et résume les résultats.
- **Datasets publics gratuits à examiner** :
  - TrashNet : https://github.com/garythung/trashnet
  - TACO — Trash Annotations in Context : http://tacodataset.org/
- **Évaluation** : Pour la classification : F1 macro et matrice de confusion. Pour la détection : mAP, précision, rappel et latence.
- **Piste de contribution scientifique** : Concevoir une méthode efficace sur des scènes réalistes, améliorer les classes minoritaires ou étudier le compromis entre précision et coût de calcul.
- **Applications** : Recyclage, gestion des déchets, économie circulaire et robotique de tri.
- **Références scientifiques récentes à étudier** :
  - Tran, T. et Hu, B. (2025). *TrashDet: Iterative Neural Architecture Search for Efficient Waste Detection*. arXiv:2512.20746.
  - Darisang, L. A., Dwisetio, S. K., Edbert, I. S. et Aulia, A. (2025). *Real-Time Waste Detection Using YOLO, SSD, and Faster R-CNN Integrated with CNN-Based Classification*. Proceedings of RITECH 2025, SciTePress, 76–83. https://doi.org/10.5220/0014276000004928

---

### Sujet 4 : Détection de défauts industriels avec peu d’images annotées — *“Few-Shot and Unsupervised Deep Learning for Industrial Visual Defect Detection”*

- **Problématique** : Repérer les anomalies ou défauts de surface lorsque les images défectueuses sont rares et que les annotations pixel par pixel sont coûteuses.
- **Travail à réaliser** :
  - Choisir une ou plusieurs catégories industrielles du dataset et étudier la différence entre images normales et anormales.
  - Établir une baseline d’apprentissage supervisé ou de détection d’anomalies entraînée principalement sur des exemples normaux.
  - Comparer au moins deux approches, par exemple un autoencodeur et une méthode fondée sur des caractéristiques pré-entraînées.
  - Évaluer à la fois la détection au niveau de l’image et, si les masques sont disponibles, la localisation des défauts.
  - Mesurer les performances avec peu d’exemples annotés et faire varier le nombre d’exemples disponibles.
  - Étudier les faux positifs, les défauts subtils et la capacité à généraliser à des catégories non vues.
  - Produire une interface affichant le score d’anomalie et, lorsque possible, une carte des régions suspectes.
- **Datasets publics gratuits à examiner** :
  - MVTec AD : https://www.mvtec.com/research-teaching/datasets/mvtec-ad
  - VisA : https://github.com/amazon-science/spot-diff
- **Évaluation** : AUROC et AUPRO ou métriques adaptées à la détection d’anomalies ; précision/rappel et IoU pour la localisation selon les annotations.
- **Piste de contribution scientifique** : Réduire la dépendance aux annotations, améliorer la localisation des défauts ou démontrer une meilleure généralisation avec peu de données.
- **Applications** : Contrôle qualité, inspection industrielle et industrie 4.0.
- **Références scientifiques récentes à étudier** :
  - Santos, J., Tran, T. et Rippel, O. (2023). *Optimizing PatchCore for Few/many-shot Anomaly Detection*. arXiv:2307.10792.
  - Jeong, J., Zou, Y., Kim, T., Zhang, D., Ravichandran, A. et Dabeer, O. (2023). *WinCLIP: Zero-/Few-Shot Anomaly Classification and Segmentation*. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR).
  - Heckler, L., König, R. et Bergmann, P. (2023). *Exploring the importance of pretrained feature extractors for unsupervised anomaly detection and localization*. CVPR Workshops, 2916–2925.

---

### Sujet 5 : Détection précoce du feu et de la fumée — *“Early Fire and Smoke Detection Using Deep Learning and Computer Vision”*

- **Problématique** : Détecter le feu et/ou la fumée dans des images ou vidéos de surveillance, en cherchant à réduire les fausses alertes et à identifier les signes précoces.
- **Travail à réaliser** :
  - Étudier les classes du dataset et distinguer les images de feu, de fumée, les scènes normales et les objets visuellement confondants.
  - Préparer les données et établir une baseline de classification ou de détection d’objets selon les annotations disponibles.
  - Entraîner un modèle de détection, par exemple YOLO, et comparer différentes tailles ou configurations du modèle.
  - Mesurer précision, rappel, mAP et latence ; porter une attention particulière au rappel des cas de feu et de fumée.
  - Analyser les faux positifs (nuages, brouillard, lumière, vapeur) et les faux négatifs, notamment pour les petits foyers.
  - Si des vidéos sont disponibles, tester une stratégie temporelle pour stabiliser les alertes et mesurer le délai de détection.
  - Développer une démonstration qui affiche les détections et une alerte expérimentale, sans la présenter comme un système de sécurité certifié.
- **Datasets publics gratuits à examiner** :
  - D-Fire : https://github.com/gaia-solutions-on-demand/DFireDataset
  - DFS Fire-Smoke Dataset : https://github.com/siyuanwu/DFS-FIRE-SMOKE-Dataset
  - FLAME — incendies de forêt et images aériennes : https://www.mdpi.com/2076-3417/15/18/10255
- **Évaluation** : Précision, rappel, F1-score, mAP, taux de fausses alertes et, si la vidéo le permet, délai de détection.
- **Piste de contribution scientifique** : Développer un modèle léger, réduire les fausses alertes ou améliorer la détection des petits foyers dans des conditions difficiles.
- **Applications** : Surveillance des bâtiments, prévention des incendies et surveillance des espaces naturels. Une validation en conditions réelles et des exigences de sécurité sont nécessaires avant tout usage opérationnel.
- **Références scientifiques récentes à étudier** :
  - Kaya, U., Uluırmak, B. A. et Kurban, R. (2025). *Enhancing Fire and Smoke Detection with YOLOv8: A Comparative Study of Self-Supervised Learning and Attention Mechanisms*. 2025 10th International Conference on Computer Science and Engineering (UBMK), IEEE, 1036–1041. https://doi.org/10.1109/UBMK67458.2025.11206954
  - Li, M., Zhang, X., Cheng, Y., Huo, G. et Xu, F. (2025). *FireLight-YOLO: a lightweight model for real-time forest fire detection*. Journal of Beijing Forestry University. https://doi.org/10.12171/j.1000-1522.20250219

---

### Sujet 6 : Classification des lésions cutanées avec IA explicable — *“Deep Learning-Based Skin Lesion Classification Using Computer Vision and Explainable AI”*

- **Problématique** : Classifier des images dermatoscopiques de lésions cutanées et étudier l’explicabilité et la robustesse des prédictions.
- **Travail à réaliser** :
  - Choisir une tâche de classification et examiner la signification des classes, la provenance des images et les éventuels déséquilibres.
  - Vérifier les doublons et, autant que possible, effectuer une séparation des données au niveau du patient afin d’éviter les fuites entre entraînement et test.
  - Comparer un CNN de référence et des architectures de transfert d’apprentissage, par exemple ResNet ou EfficientNet.
  - Évaluer avec F1 macro, sensibilité par classe, spécificité, matrice de confusion et calibration ; ne pas se limiter à l’accuracy.
  - Utiliser Grad-CAM ou une méthode comparable pour analyser les régions de l’image associées aux prédictions.
  - Étudier le déséquilibre des classes, la robustesse et les limites de généralisation ; documenter clairement les biais possibles.
  - Créer un prototype de recherche qui affiche la prédiction, les scores par classe et une carte explicative, avec avertissement explicite qu’il ne s’agit pas d’un outil de diagnostic clinique.
- **Datasets publics gratuits à examiner** :
  - HAM10000 : https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000
  - ISIC Archive : https://www.isic-archive.com/
- **Évaluation** : F1 macro, sensibilité/spécificité par classe, matrice de confusion, AUROC selon la tâche et calibration. Séparation des données au niveau patient recommandée.
- **Piste de contribution scientifique** : Améliorer la performance sur les classes minoritaires, étudier l’explicabilité ou mesurer la robustesse entre sources d’images.
- **Applications** : Recherche en imagerie médicale et analyse assistée des lésions cutanées. Le prototype n’est pas un dispositif médical et ne doit pas être utilisé pour établir un diagnostic.
- **Références scientifiques récentes à étudier** :
  - Jang et Park (2024). *Development and Validation of Adaptable Skin Cancer Classification System Using Dynamically Expandable Representation*. Healthcare Informatics Research, avril 2024.
  - Miętkiewicz, Ł. et al. (2025). *The Skin Game: Revolutionizing Standards for AI Dermatology Model Comparison*. arXiv:2502.02500.
# Rédiger un article scientifique — De l’idée à la rédaction : Guide pour les étudiants

---

## 1. Types de publications (Slide 2)

1. **Article de journal** : Travail abouti, évaluation longue et approfondie.
2. **Article de conférence** : Résultats récents, format court, présentation orale.
3. **Revue de littérature** : Synthèse critique d’un domaine (*survey*).
4. **Short paper et poster** : Résultats préliminaires, idées en cours de maturation.

---

## 2. Qu’est-ce qu’un bon article ? (Slide 3)

- Un problème clairement posé.
- Une contribution originale et identifiable.
- Des résultats solides et reproductibles.
- Une rédaction rigoureuse et lisible.

---

## 3. La structure IMRaD (Slide 4)

Forme de sablier : **du général au spécifique, puis retour au général**.

1. **Introduction** — *Pourquoi ?* Contexte, problème, contribution.
2. **Méthodes** — *Comment ?* Données, algorithmes, protocole.
3. **Résultats** — *Qu’a-t-on trouvé ?* Chiffres, figures, tableaux.
4. **Discussion** — *Et alors ?* Interprétation, limites, perspectives.

---

## 4. Les sections de l’article

### 4.1 Titre (Slide 5)
- **TITRE FAIBLE** : *Étude de la classification d’images*
  - Problème : Vague — ni méthode, ni résultat, ni périmètre.
- **TITRE EFFICACE** : *Impact du bruit gaussien sur la robustesse de classifieurs SVM et k-NN*
  - Qualités : Précis, informatif, sans abréviation inutile.

### 4.2 Le résumé — Abstract (Slide 6)
**150 à 250 mots · à rédiger en dernier**
1. **Contexte** : Situer le domaine en une phrase.
2. **Problème** : Ce qui manque ou ne fonctionne pas.
3. **Méthode** : L’approche proposée.
4. **Résultats** : Chiffres clés, comparaison avec l’existant.
5. **Conclusion** : Portée et apport du travail.

### 4.3 Mots-clés (Slide 7)
- **4 à 6 mots-clés**.
- Cohérents avec le titre et le résumé.
- Termes standards du domaine, sans abréviation maison.
- Ce sont eux que les moteurs de recherche indexent.

### 4.4 Introduction (Slide 8)
Logique d’entonnoir : **du général au spécifique**.
1. **Contexte** : Le domaine et son importance.
2. **Problématique** : La question que traite l’article.
3. **Limites** : Ce que l’existant ne résout pas.
4. **Contribution** : Ce que l’article apporte.
5. **Plan** : Organisation du reste de l’article.

### 4.5 État de l’art (Slide 9)
- **À ÉVITER** :
  - Une liste d’articles résumés un par un.
  - Aucun lien entre les travaux cités.
- **À PRIVILÉGIER** :
  - Un plan par thèmes ou par approches.
  - Une comparaison critique : forces et limites.
  - Le manque identifié qui justifie la contribution.

### 4.6 Méthodologie / Approche proposée (Slides 10–11)
Écrire la section dans cet ordre afin que **le lecteur puisse refaire chaque étape** :
1. **Prétraitement** : Taille des images, bruit, découpage.
2. **Modèle** : Algorithme et paramètres.
3. **Entraînement** : Protocole, graines, environnement.
4. **Évaluation** : Métriques et nombre d’essais.

**Exemple comparatif :**
- **PARAGRAPHE FAIBLE** : *Nous avons entraîné un SVM sur les images et ajouté du bruit.*
  - Il manque : taille du jeu, découpage, type et niveau de bruit, paramètres, version.
- **PARAGRAPHE REPRODUCTIBLE** : *Les 3 000 images (64×64, niveaux de gris) sont séparées en 70 % apprentissage et 30 % test (graine = 42). Un bruit gaussien ($\sigma = 15, 30$) est ajouté à 25 % des images de test. Un SVM à noyau RBF ($C = 10$, $\gamma = 0.01$) est entraîné avec scikit-learn 1.4.1.*

### 4.7 Résultats expérimentaux + Discussion (Slides 12–14)
- **Règles pour les Résultats** :
  - Décrire le protocole et les métriques.
  - Comparer avec les méthodes existantes.
  - Présenter les résultats sans les interpréter.
  - Donner **moyenne et écart-type** sur plusieurs essais.
  - **ATTENTION** : *Pas de résultat sans protocole, pas de protocole sans comparaison.*
- **Les 3 piliers visuels (Slide 13)** :
  1. **Protocole & Données** : Le terrain de l’expérience. Détail exact des jeux de données utilisés.
  2. **Métriques d’évaluation** : Comment le succès est mesuré (précision, erreur, vitesse, etc.).
  3. **Comparaison (Baseline)** : Vos résultats face à l’état de l’art actuel (Baseline vs Notre Approche).
- **Règles pour la Discussion (Slide 14)** :
  - Interpréter les résultats, pas seulement les répéter.
  - Expliquer aussi les échecs et les cas limites.
  - Indiquer les limites et les menaces à la validité.
  - **QUESTION CLÉ** : *Pourquoi la méthode fonctionne-t-elle (ou pas) ?*

### 4.8 Consignes pour les figures et tableaux (Slides 15–16)
**Règle d’or : 1 FIGURE = 1 MESSAGE**
1. **Un message par figure** : Le lecteur comprend l’idée en quelques secondes (éviter les graphiques surchargés/illisibles).
2. **Légendes complètes** : Titre, axes, unités — la figure se lit sans le texte.
3. **Citées dans le texte** : Chaque figure est annoncée puis commentée (jamais orpheline).
4. **Lisibles** : Polices assez grandes, bons contrastes, lisibles à l’impression.

**Checklist de conformité (Slide 16) :**
- [ ] Parfaitement lisible (taille des polices, contrastes).
- [ ] Légende explicite et autonome.
- [ ] Citée et analysée dans le texte (jamais orpheline).
- [ ] Utilisation stratégique (tableaux, schémas, graphiques).

### 4.9 Conclusion & Perspectives (Slide 17)
1. **Rappeler** : La contribution et les principaux résultats, sans copier le résumé.
2. **Limiter** : Reconnaître honnêtement les limites du travail.
3. **Ouvrir** : Proposer des pistes concrètes pour la suite.

---

## 5. Style, Éthique, Citations et Reproductibilité

### 5.1 Style et Éthique (Slide 18)
- Phrases courtes et précises.
- **Un paragraphe = une idée**.
- Aucune affirmation sans preuve ni référence.
- Éviter les adjectifs vagues (« très », « énorme »).
- **PRINCIPE** : *Écrire pour être compris, pas pour impressionner.*

### 5.2 Citations et Références (Slide 19)
- Citer toute idée ou résultat emprunté.
- Un style unique (IEEE, APA…).
- Citations et bibliographie parfaitement cohérentes.
- Vérifier chaque source avant de la citer.
- **RAPPEL** : *Citer, c’est être honnête et permettre au lecteur de vérifier.*

### 5.3 Reproductibilité (Slide 20)
- Partager code et données (GitHub, Zenodo).
- Fixer les graines aléatoires.
- Indiquer les versions des bibliothèques.
- Décrire les paramètres de chaque expérience.
- **LE TEST** : *Un lecteur peut-il retrouver vos chiffres sans vous écrire ?*

---

## 6. Ressources et outils (Slide 21)

1. **Rédaction** : Overleaf (LaTeX), templates IEEE et Springer.
   - Academic Journal Templates : https://nl.overleaf.com/latex/templates/tagged/academic-journal
   - IEEE Conference Template : https://www.overleaf.com/latex/templates/ieee-conference-template/grfzhhncsfqn
2. **Recherche d’articles scientifiques** :
   - Google Scholar : https://scholar.google.com
   - Connected Papers : https://www.connectedpapers.com
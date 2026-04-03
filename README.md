#  **Maintenance Prédictive Industrielle** (AI4I 2020)

##  **Présentation du Projet**
Ce projet vise à **anticiper les défaillances** de machines industrielles en utilisant des techniques avancées de **Machine Learning**. L'objectif est de transformer des données provenant de capteurs en **alertes actionnables** pour réduire les **arrêts de production non planifiés**.

> **Problématique :** Peut-on prédire avec précision la **panne d'une machine** à partir de ses paramètres physiques avant qu'elle ne survienne ?

##  **Le Dataset**
Le dataset utilisé est le **AI4I 2020 Predictive Maintenance Dataset** (Kaggle). Il contient **10 000 observations** et 14 variables clés.

### **Variables analysées :**
* **Physiques :** Température de l'air, température du processus, vitesse de rotation [rpm], couple [Nm].
* **Usure :** Temps d'utilisation de l'outil (**Tool wear**).
* **Cible :** **Machine failure** (0 = fonctionnement normal, 1 = panne).

##  **Méthodologie & Engineering**
Pour maximiser la **performance du modèle**, des étapes critiques ont été réalisées :

1.  **Feature Engineering :** Création de nouvelles variables pour capturer des **signaux faibles** :
    * `delta_temp` : **Écart thermique** interne.
    * `power_W` : **Puissance mécanique** calculée (Couple × Vitesse).
    * `wear_torque_index` : **Synergie** entre l'usure et la force exercée.
2.  **Gestion du déséquilibre (SMOTE) :** Le dataset original ne contient que **3,39% de pannes**. L'application de la technique **SMOTE** a permis d'équilibrer les classes pour éviter que le modèle ne soit **biaisé**.
3.  **Normalisation :** Utilisation de **StandardScaler** pour les modèles sensibles à l'échelle.

##  **Modélisation et Résultats**
Quatre modèles ont été mis en compétition :

*  **Random Forest (Champion) :** Meilleur équilibre avec une **Accuracy de 97,9%**.
*  **Gradient Boosting**.
*  **SVM (Support Vector Machine)**.
*  **Régression Logistique**.

##  **Impact Business**
* **Réduction des coûts :** Identification proactive des pannes majeures.
* **Maintenance Proactive :** Planification basée sur l'**usure réelle**.
* **Aide à la décision :** Indicateurs fiables pour le **Bureau d'Études**.

---
**Auteur :** Emmanuel Adja - **Data Analyst**

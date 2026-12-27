# deep-hedging_project
# Deep Hedging

Ce projet a été effectué par Christophe Tremblay (étudiant en physique à l'Université de Sherbrooke, christophe.tremblay2@usherbrooke.ca) et supervisé par le Prof. Frédéric Godin (Concordia University) dans le cadre du cours PHQ662. 

Résumé: 

Le deep hedging constitue un outil prometteur en finance quantitative et fait l'objet de recherches actuelles. Cet ouvrage vise à en étudier le fonctionnement et à évaluer ses performances en reproduisant des résultats établis dans la littérature. Dans un premier temps, son efficacité est étudiée dans le cadre du modèle de Black-Scholes. Ensuite, les résultats de François et al. (2025) sont reproduits dans le contexte d'un modèle GJR-GARCH, permettant notamment d'examiner le potentiel spéculatif des stratégies apprises par le réseau de neurones. Enfin, le problème est étendu à la couverture des options américaines afin d'explorer les possibilités d'application du deep hedging à des instruments financiers plus complexes.

Structure des fichiers: 

 Black-Scholes
  - Deep_hedging_BS ---> Couverture dynamique avec un réseau de neurones pour le modèle de Black-Scholes 
  - Devoir_MACF402.ipynb ----> Delta hedging dans le cadre d'un modèle de Black-Scholes

Couverture dans le cadre du modèle GJR-GARCH:
 GJR-GARCH 
  - deep_hedging.py ----> Initialisation du réseau de neurones et de ses attributs 
  - delta_hedging.py ----> Couverture delta
  - Exercice.py  -----> Règle de Longstaff-Schwartz (Appliqué si l'option est américaine) 
  - prepare.py ---> Trouve le prix initial de l'option et applique Exercice.py aux trajectoires physiques
  - results.py ---> Graphiques
  - run_all.py ----> Entraîne + Applique la meilleure stratégie de couverture 
  - Test.py  ----> Code pour appliquer la meilleure stratégie 
  - Training.py ----> Code pour entraîner le réseaud neurones 
  - config.py ----> Paramètres à ajuster au besoin

  
-Installation de python 3.12.7 requise

-Instalation des librairies requise:
  os 
  matplotlib 
  torch
  torch.nn
  math
  json
  argparse
  scipy.stats

Commandes pour éxécuter dans le terminal: 

python .\run_all.py 
python .\results.py
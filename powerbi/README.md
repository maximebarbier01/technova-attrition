# TechNova | Tableau de bord RH

[Consulter les trois pages du rapport au format PDF](TechNova.pdf)

## Générer le rapport interactif

Depuis la racine du dépôt sous WSL, avec Python 3.10+ et le fichier local
`data/interim/data_eda.csv`, créer un projet dans un **nouveau dossier** :

```bash
python3 powerbi/build.py /mnt/c/Users/maxim/TechNovaBI --windows-path C:/Users/maxim/TechNovaBI
```

Adapter les deux chemins au même dossier Windows. Ouvrir TechNova.pbip dans
Power BI Desktop, puis Accueil > Actualiser et enregistrer. Garder rh.csv et
les dossiers Report et SemanticModel avec le fichier projet.

Après mise à jour des données, sans remplacer la mise en page :

```bash
python3 powerbi/build.py /mnt/c/Users/maxim/TechNovaBI --refresh
```

Puis actualiser dans Desktop. Source : CSV local, pas de connexion SQL.

## Lecture

1. Pilotage RH : comparer le volume et le taux de départ par poste.
2. Conditions de travail : taux selon les heures supplémentaires, les déplacements,
   le revenu et la satisfaction (faible jusqu’à 2 inclus, moyenne jusqu’à 3 inclus,
   élevée au-delà). Les tranches sont descriptives, pas des quintiles.
3. Priorités RH : comparer les départs par poste et déplacements avec les taux
   par ancienneté. Vérifier les effectifs via les infobulles. Le filtre département
   est indépendant sur chaque page.

Salariés = somme des effectifs, départs inclus. Départs = somme des sorties.
Taux = départs / salariés dans le groupe. Part des départs = départs du groupe /
départs de la sélection. Contrôle sans filtre : 237 / 1 470 = 16,1 %.
Il ne s’agit ni d’un taux annualisé ni d’une prédiction individuelle.

Le CSV agrégé ne contient pas les identifiants. Certains groupes restent très petits :
ne pas diffuser les données ou le cache Power BI et éviter de conclure sur ces groupes.

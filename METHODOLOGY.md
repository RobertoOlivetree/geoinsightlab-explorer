# Methodology

## 1. Unit of analysis

The principal unit is the building. Each record includes location, administrative context, population attributes, counts of nearby services, mean service distance and stored clustering labels.

## 2. Clustering

The application supports K-Means, Gaussian Mixture Model and Agglomerative Clustering. Variables are standardised before model fitting. The Silhouette score is reported for recomputed solutions.

## 3. Urban-attractiveness index

Selected service-access variables are standardised. Mean distance is inverted because it is a cost indicator. PCA is applied and the first component is oriented so that better service conditions produce higher scores. The score is rescaled to 0–1 and classified by quintiles.

## 4. Explainable AI

Interpretable surrogate classifiers reproduce stored cluster labels. Decision Trees provide direct rules; Random Forests provide global feature importance. SHAP supplies local contributions for an individual building.

## 5. Spatial autocorrelation

Global Moran's I is calculated with row-standardised k-nearest-neighbour weights and 999 permutations. Large datasets are sampled with a fixed random seed for web performance.

## 6. Limitations

Interactive recomputation may not reproduce every final numerical result reported in the thesis because users may alter variables, geographic filters and model parameters. The stored cluster columns preserve the supplied thesis solutions.

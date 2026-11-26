# Notebooks

`paper_experiments.ipynb` is the original study notebook (Google Colab, comments in Turkish). It compares three
code representations (TF-IDF, Doc2Vec, CodeBERT mean-pooled embeddings) with four classifiers (Logistic Regression,
KNN, Naive Bayes, XGBoost) on an 80/20 stratified split with 5-fold cross-validation, and ends with per-language
accuracy and an error analysis of the best model.

The reproducible version of the winning configuration (TF-IDF + XGBoost) lives in `ml/` and is run with
`python -m ml.train`; it does not need a GPU or CodeBERT.

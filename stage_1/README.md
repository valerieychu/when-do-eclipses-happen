## Folder Setup

- `01_initial_setup.R`: reading in the data, cleaning, performing EDA.

- `02_data_split.R`: splitting the data into training and testing, then folding via V-Fold Cross Validation.

- `03_recipes.R`: creating basic, tree-based, feature engineered, then feature engineered tree-based recipes.

- `04_baseline.R`: baseline null model with basic recipe

- `04_bt_complex.R`: boosted tree model with feature engineered recipe

- `04_bt.R`: boosted tree model with basic recipe

- `04_en_complex.R`: elastic net model with feature engineered recipe

- `04_en.R`: elastic net model with basic recipe

- `04_knn_complex.R`: k nearest neighbors model with feature engineered recipe

- `04_knn.R`: k nearest neighbors model with basic recipe

- `04_logistic.R`: logistic model with basic recipe

- `04_mars_complex.R`: multivariate adaptive regression splines model with feature engineered recipe

- `04_mars.R`: multivariate adaptive regression splines model with basic recipe

- `04_nn_complex.R`: neural network model with feature engineered recipe

- `04_nn.R`: neural network model with basic recipe

- `04_rf_complex.R`: random forest model with feature engineered recipe

- `04_rf.R`: random forest model with basic recipe

- `04_svm_poly_complex.R`: support vector machine polynomial model with feature engineered recipe

- `04_svm_poly.R`: support vector machine polynomial model with basic recipe

- `04_svm_radial_complex.R`: support vector machine radial model with feature engineered recipe

- `04_svm_radial.R`: support vector machine radial model with basic recipe

- `05_model_assessment.R`: assessing each model on our metric, ROC AUC, to evaluate performance

The 'results' folder contains the tuned results for each of the models in the 04 stage.
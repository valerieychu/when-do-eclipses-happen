## Folder Setup

- `01_initial_setup_refined.R`: loading the results (ROC AUCs) from stage_1 and loading our cleaned data.

- `02_data_split_refined.R`: splitting the data into training and testing, then folding via V-Fold Cross Validation.

- `03_recipes_refined.R`: basic recipes to use on our refined models.

- `04_bt_refined.R`: refined boosted tree model with basic recipe.

- `04_ensemble_model_refined.R`: ensemble model considering refined boosted tree, refined neural network, and refined random forest models from stage 2

- `04_ensemble_model.R`: ensemble model considering boosted tree, neural network, and random forest models from stage 1

- `04_nn_refined.R`: refined neural network model with basic recipe.

- `04_rf_refined.R`: refined random forest model with basic recipe.

- `05_assess_ensemble_refined.R`: ensemble model made with refined models: autoplots for members, weights, coefficients. Assessments with ROC AUC and accuracy. Confusion matrix. 

- `05_assess_ensemble.R`: ensemble model: autoplots for members, weights, coefficients. Assessments with ROC AUC and accuracy. Confusion matrix. 

- `05_model_assessment.R`: assessing each model on our metric, ROC AUC, to evaluate performance. 


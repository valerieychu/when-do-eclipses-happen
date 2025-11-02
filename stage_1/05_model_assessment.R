# Model assessment ---- Final Project Stat 301-3

# load libraries
library(tidyverse)
library(tidymodels)
library(here)

# load fitted models
load(here("stage_1/results/fit_null.rda"))
load(here("stage_1/results/fit_logistic.rda"))
load(here("stage_1/results/tuned_bt.rda"))
load(here("stage_1/results/tuned_bt_complex.rda"))
load(here("stage_1/results/tuned_en.rda"))
load(here("stage_1/results/tuned_en_complex.rda"))
load(here("stage_1/results/tuned_rf.rda"))
load(here("stage_1/results/tuned_rf_complex.rda"))
load(here("stage_1/results/tuned_svm_radial.rda"))
load(here("stage_1/results/tuned_svm_radial_complex.rda"))
load(here("stage_1/results/tuned_svm_poly.rda"))
load(here("stage_1/results/tuned_svm_poly_complex.rda"))
load(here("stage_1/results/tuned_knn.rda"))
load(here("stage_1/results/tuned_knn_complex.rda"))
load(here("stage_1/results/tuned_mars.rda"))
load(here("stage_1/results/tuned_mars_complex.rda"))
load(here("stage_1/results/tuned_nn.rda"))
load(here("stage_1/results/tuned_nn_complex.rda"))


metrics <- 
  as_workflow_set(
    "Null model" = fit_null,
    "Logistic model" = fit_logistic,
    "Boosted tree" = tuned_bt,
    "Boosted tree complex" = tuned_en_complex,
    "Elastic net" = tuned_en,
    "Elastic net complex" = tuned_en_complex,
    "Random forest" = tuned_rf,
    "Random forest complex" = tuned_rf_complex,
    "SVM Radial" = tuned_svm_radial,
    "SVM Radial complex" = tuned_svm_radial_complex,
    "SVM Poly" = tuned_svm_poly,
    "SVM Poly complex" = tuned_svm_poly_complex,
    "KNN" = tuned_knn,
    "KNN complex" = tuned_knn_complex,
    "MARS" = tuned_mars,
    "MARS complex" = tuned_mars_complex,
    "Neural network" = tuned_nn,
    "Neural network complex" = tuned_nn_complex
  ) |> 
  collect_metrics() |> 
  filter(.metric == "roc_auc") |> 
  group_by(wflow_id) |> 
  slice_max(mean) |> 
  select(wflow_id, .metric, mean, std_err)

# Ensure metrics are in the same order as models in the tibble
metrics <- metrics %>%
  arrange(match(wflow_id, c("Null model", "Logistic model", 
                            "Boosted tree", "Boosted tree complex",
                            "Elastic net", "Elastic net complex", 
                            "Random forest", "Random forest complex", 
                            "SVM Radial", "SVM Radial complex", 
                            "SVM Poly", "SVM Poly complex",
                            "KNN", "KNN complex", 
                            "MARS", "MARS complex",
                            "Neural network", "Neural network complex")))


att1_results <- tibble(
  model = c("Null model", "Logistic model", 
            "Boosted tree", "Boosted tree complex",
            "Elastic net", "Elastic net complex", 
            "Random forest", "Random forest complex",
            "SVM Radial", "SVM Radial complex", 
            "SVM Poly", "SVM Poly complex",
            "KNN", "KNN complex",
            "MARS", "MARS complex",
            "Neural network", "Neural network complex"),
  metric = "ROC AUC",
  runtime = c(tictoc_null |> pull(runtime), 
              tictoc_logistic |> pull(runtime), 
              tictoc_bt |> pull(runtime),
              tictoc_bt_complex |> pull(runtime),
              tictoc_en |>  pull(runtime),
              tictoc_en_complex |>  pull(runtime),
              tictoc_rf |> pull(runtime),
              tictoc_rf_complex |> pull(runtime),
              tictoc_svm_radial |> pull(runtime),
              tictoc_svm_radial_complex |> pull(runtime),
              tictoc_svm_poly |>  pull(runtime),
              tictoc_svm_poly_complex |>  pull(runtime),
              tictoc_knn |>  pull(runtime),
              tictoc_knn_complex |>  pull(runtime),
              tictoc_mars |>  pull(runtime),
              tictoc_mars_complex |>  pull(runtime),
              tictoc_nn |>  pull(runtime),
              tictoc_nn_complex |>  pull(runtime)),
  mean = metrics$mean,
  std_err = metrics$std_err) |> 
  arrange(desc(mean)) |> 
  select(model, metric, mean, runtime, std_err)

# save out
save(att1_results, file = here("stage_1/results/att1_results_table.rda"))


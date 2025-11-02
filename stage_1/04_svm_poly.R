# STAT 301-3
# Final Project
# Stage 1
# SVM Poly Model

# load packages ----
library(tidyverse)
library(tidymodels)
library(here)
library(tictoc)
library(stacks)
library(doMC)

# handle common conflicts
tidymodels_prefer()

## Load recipes and folds ----
load(here("stage_1/results/eclipse_split.rda"))
load(here("stage_1/results/eclipse_folds.rda"))
load(here("stage_1/results/recipe_basic.rda"))

# parallel processing
registerDoMC(cores = parallel::detectCores(logical = TRUE))

# handle common conflicts
tidymodels_prefer()

# SVM Model

set.seed(4820)
# model specifications
svm_poly_model <-
  svm_poly(cost = tune(),
          degree = tune(),
          scale_factor = tune()) |>
  set_mode("classification") |>
  set_engine("kernlab")

# define workflow ----
svm_poly_wflow <-
  workflow() |>
  add_model(svm_poly_model) |>
  add_recipe(recipe_basic)

# extract parameters
svm_poly_param <- hardhat::extract_parameter_set_dials(svm_poly_model)

# define grid
svm_poly_grid <- grid_regular(svm_poly_param, levels = 3)

# start clock 
tic.clearlog() # clear log
tic("SVM POLY: basic recipe") # start clock

tuned_svm_poly <- svm_poly_wflow |>
  tune_grid(
    resamples = eclipse_folds,
    grid = svm_poly_grid,
    control = control_stack_grid(),
    metrics = metric_set(accuracy, roc_auc, sensitivity, 
                         specificity, precision, f_meas)
  )

toc(log = TRUE)

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_svm_poly <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

save(tuned_svm_poly, tictoc_svm_poly, file = here("stage_1/results/tuned_svm_poly.rda"))


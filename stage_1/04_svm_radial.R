# STAT 301-3
# Final Project
# Stage 1
# SVM Radial Model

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

set.seed(301)
# model specifications
svm_radial_model <-
  svm_rbf(cost = tune(),
          rbf_sigma = tune()) |>
  set_mode("classification") |>
  set_engine("kernlab")

# define workflow ----
svm_radial_wflow <-
  workflow() |>
  add_model(svm_radial_model) |>
  add_recipe(recipe_basic_trees)

# extract parameters
hardhat::extract_parameter_set_dials(svm_radial_model)

# set-up tuning grid ----
svm_radial_param <- hardhat::extract_parameter_set_dials(svm_radial_model)

# define grid
svm_radial_grid <- grid_regular(svm_radial_param, levels = 5)

# start clock 
tic.clearlog() # clear log
tic("SVM RADIAL") # start clock

tuned_svm_radial <- svm_radial_wflow |>
  tune_grid(
    resamples = eclipse_folds,
    grid = svm_radial_grid,
    control = control_stack_grid(),
    metrics = metric_set(accuracy, roc_auc, sensitivity, 
                         specificity, precision, f_meas)
  )

toc(log = TRUE)

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_svm_radial <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

save(tuned_svm_radial, tictoc_svm_radial, file = here("stage_1/results/tuned_svm_radial.rda"))


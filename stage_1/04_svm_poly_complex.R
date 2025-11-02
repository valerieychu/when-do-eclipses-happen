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
load(here("stage_1/results/recipe_complex.rda"))

# parallel processing
registerDoMC(cores = parallel::detectCores(logical = TRUE))

# handle common conflicts
tidymodels_prefer()

# SVM Model

set.seed(301)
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
  add_recipe(recipe_complex_trees)

# extract parameters
svm_poly_param <- hardhat::extract_parameter_set_dials(svm_poly_model)

svm_poly_recipe_param <- hardhat::extract_parameter_set_dials(recipe_complex_trees) |> 
  update(num_comp = num_comp(range = c(1, 10)))

# put recipe and model params into one object
all_param <- bind_rows(svm_poly_param, svm_poly_recipe_param)

svm_poly_grid <- grid_regular(all_param, levels = 3) 
# cost() is from -10 to 5. degree is from 1 to 3. scale_factor is from -10 to -1.
# let's set principle components to 10
# grid_regular(all_param, levels = c(5, 2, -5, 10))

# start clock 
tic.clearlog() # clear log
tic("SVM POLY: Complex") # start clock

tuned_svm_poly_complex <- svm_poly_wflow |>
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

tictoc_svm_poly_complex <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

save(tuned_svm_poly_complex, tictoc_svm_poly_complex, 
     file = here("stage_1/results/tuned_svm_poly_complex.rda"))


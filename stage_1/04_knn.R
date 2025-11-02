# STAT 301-3
# Final Project
# Stage 1
# KNN Model

# load packages ----
library(tidyverse)
library(tidymodels)
library(here)
library(doMC)
library(tictoc)
library(stacks)

# handle common conflicts
tidymodels_prefer()

## Recipes ----
load(here("stage_1/results/eclipse_split.rda"))
load(here("stage_1/results/eclipse_folds.rda"))
load(here("stage_1/results/recipe_basic.rda"))

# parallel processing
registerDoMC(cores = parallel::detectCores(logical = TRUE))

# handle common conflicts
tidymodels_prefer()


## KNN Model ----

set.seed(301)
# model specifications ----
knn_spec <- nearest_neighbor(mode = "classification",
                             neighbors = tune()) |> 
  set_engine("kknn")

# define workflows ----
knn_workflow <- workflow() |> 
  add_model(knn_spec) |> 
  add_recipe(recipe_basic)

# hyperparameter tuning values ----
knn_params <- hardhat::extract_parameter_set_dials(knn_spec)

knn_grid <- grid_regular(knn_params, levels = 5)

# start timer
tic.clearlog() # clear log
tic("KNN: basic") # start clock

# fit workflows/models ----
tuned_knn <- tune_grid(knn_workflow,
                       eclipse_folds,
                       grid = knn_grid,
                       control = control_stack_grid(),
                       metrics = metric_set(accuracy, roc_auc, sensitivity, 
                                            specificity, precision, f_meas))

toc(log = TRUE)


# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_knn <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# write out results (fitted/trained workflows) ----
save(tuned_knn, tictoc_knn, file = here("stage_1/results/tuned_knn.rda"))


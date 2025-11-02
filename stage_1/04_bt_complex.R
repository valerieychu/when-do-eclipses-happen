# STAT 301-3
# Final Project
# Stage 1
# Boosted Tree Model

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

## Boosted Tree Model ----

set.seed(301)
# model specifications ----

# boosted tree
bt_spec <- boost_tree(mode = "classification", 
                      min_n = tune(),
                      mtry = tune(), 
                      learn_rate = tune()) |> 
  set_engine("xgboost")

# define workflows ----
bt_workflow_complex <- workflow() |> 
  add_model(bt_spec) |> 
  add_recipe(recipe_complex_trees)

# start timer
tic.clearlog() # clear log
tic("Boosted tree: Compex") # start clock

# hyperparameter tuning values ----
bt_params <- hardhat::extract_parameter_set_dials(bt_spec) |> 
  update(mtry = mtry(range = c(1, 56))) |> 
  update(min_n = min_n(range = c(1, 8))) |> 
  update(learn_rate = learn_rate(range = c(-5, -0.2)))

recipe_param <- hardhat::extract_parameter_set_dials(recipe_complex) |> 
  update(num_comp = num_comp(range = c(1, 10)))

all_params <- bind_rows(bt_params, recipe_param)

bt_grid <- grid_latin_hypercube(all_params, size = 50)

# fit workflows/models ----
tuned_bt_complex <- bt_workflow_complex |> 
          tune_grid(eclipse_folds,
                    grid = bt_grid,
                    control = control_stack_grid(),
                    metrics = metric_set(accuracy, roc_auc, sensitivity, 
                                           specificity, precision, f_meas))

toc(log = TRUE)


# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_bt_complex <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# write out results (fitted/trained workflows) ----
save(tuned_bt_complex, tictoc_bt_complex, 
     file = here("stage_1/results/tuned_bt_complex.rda"))


# STAT 301-3
# Final Project
# Stage 1
# Single layer neural network model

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

set.seed(301)

# model spec 
complex_spec <- 
  mlp(hidden_units = tune(), 
      penalty = tune()) |> 
  set_mode("classification") |> 
  set_engine("nnet")

# define workflow 
nn_wflow_complex <- workflow() |> 
  add_recipe(recipe_complex_trees) |> 
  add_model(complex_spec)

# hyperparameter tuning values
nn_params <- hardhat::extract_parameter_set_dials(complex_spec) |> 
  update(hidden_units = hidden_units(c(5, 15)),
         penalty = penalty(c(0.1, 0.001)))

recipe_param <- hardhat::extract_parameter_set_dials(recipe_complex) |> 
  update(num_comp = num_comp(range = c(1, 10)))

all_params <- bind_rows(nn_params, recipe_param)

# grid
nn_grid <- grid_latin_hypercube(all_params, size = 50)

# tune/fit workflow/model 
tic.clearlog()
tic("NN: complex")

tuned_nn_complex <- 
  nn_wflow_complex |> 
  tune_grid(resamples = eclipse_folds,
            grid = nn_grid,
            control = control_stack_grid(),
            metrics = metric_set(accuracy, roc_auc, sensitivity, 
                                 specificity, precision, f_meas))

toc(log = TRUE)

time_log <- tic.log(format = FALSE)

tictoc_nn_complex <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# write out results (fitted/trained workflows & runtime info) ----
save(tuned_nn_complex, tictoc_nn_complex, 
     file = here("stage_1/results/tuned_nn_complex.rda"))

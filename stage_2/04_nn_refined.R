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
load(here("stage_2/results/eclipse_split.rda"))
load(here("stage_2/results/eclipse_folds.rda"))
load(here("stage_2/results/recipe_basic.rda"))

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
simple_wflow <- workflow() |> 
  add_recipe(recipe_basic) |> 
  add_model(complex_spec)

# hyperparameter tuning values
complex_grid <- 
  expand.grid(hidden_units = c(12.5, 15, 17.5), penalty = c(0.2, 0.1, 0))

# from previous autoplot:
  # most optimal # hidden unit is 15
  # most optimal regulatization is 0.100

# tune/fit workflow/model 
tic.clearlog()
tic("NN: refined")

tuned_nn_refined <- 
  simple_wflow |> 
  tune_grid(resamples = eclipse_folds,
            grid = complex_grid,
            control = control_stack_grid(),
            metrics = metric_set(accuracy, roc_auc, sensitivity, 
                                 specificity, precision, f_meas))

toc(log = TRUE)

time_log <- tic.log(format = FALSE)

tictoc_nn_refined <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# write out results (fitted/trained workflows & runtime info) ----
save(tuned_nn_refined, tictoc_nn_refined, 
     file = here("stage_2/results/tuned_nn_refined.rda"))

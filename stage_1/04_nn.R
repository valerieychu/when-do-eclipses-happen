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
load(here("stage_1/results/recipe_basic.rda"))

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
  expand.grid(hidden_units = c(5, 10, 15), penalty = c(0.1, 0.01, 0.001))

# tune/fit workflow/model 
tic.clearlog()
tic("NN: Basic")

tuned_nn <- 
  simple_wflow |> 
  tune_grid(resamples = eclipse_folds,
            grid = complex_grid,
            control = control_stack_grid(),
            metrics = metric_set(accuracy, roc_auc, sensitivity, 
                                 specificity, precision, f_meas))

toc(log = TRUE)

time_log <- tic.log(format = FALSE)

tictoc_nn <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# write out results (fitted/trained workflows & runtime info) ----
save(tuned_nn, tictoc_nn, file = here("stage_1/results/tuned_nn.rda"))

# stop
# stopCluster(cl)
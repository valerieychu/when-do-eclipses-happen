# STAT 301-3
# Final Project
# Stage 1
# MARS model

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
mars_model <- mars(
  mode = "classification",
  num_terms = tune(),
  prod_degree = tune(),
) |> 
  set_engine("earth")

# define workflow 
mars_wkflow_complex <- workflow() |> 
  add_model(mars_model) |> 
  add_recipe(recipe_complex)

# hyperparameter tuning values 
mars_param <- hardhat::extract_parameter_set_dials(mars_model) |> 
  update(num_terms = num_terms(range = c(1,5)))

recipe_param <- hardhat::extract_parameter_set_dials(recipe_complex) |> 
  update(num_comp = num_comp(range = c(1, 10)))

all_params <- bind_rows(mars_param, recipe_param)

# grid
mars_grid <- grid_latin_hypercube(all_params, size = 50)

# tune/fit workflow/model 
tic.clearlog() 
tic("MARS: Complex")

tuned_mars_complex <- mars_wkflow_complex |> 
  tune_grid(
    resamples = eclipse_folds,
    grid = mars_grid,
    control = control_grid(save_workflow = TRUE),
    metrics = metric_set(accuracy, roc_auc, sensitivity, 
                         specificity, precision, f_meas)
  )

toc(log = TRUE)

time_log <- tic.log(format = FALSE)

tictoc_mars_complex <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# stopCluster(cl)

# write out results (fitted/trained workflows & runtime info) ----
save(tuned_mars_complex, tictoc_mars_complex, 
     file = "stage_1/results/tuned_mars_complex.rda")


# STAT 301-3
# Final Project
# Stage 1
# Random forest model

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
rf_spec <- 
  rand_forest(min_n = tune(), 
              mtry = tune(),
              trees = 1000) %>%
  set_engine("ranger") %>% 
  set_mode("classification")

# define workflow
rf_wflow <- workflow() |> 
  add_model(rf_spec) |> 
  add_recipe(recipe_basic_trees)

# Define hyperparameter grid 
rf_params <- extract_parameter_set_dials(rf_spec) |> 
  update(mtry = mtry(range = c(1, 30))) |> 
  update(min_n = min_n(range = c(1, 8)))

rf_grid <- grid_regular(rf_params, levels = 5)

# tune/fit workflow/model ----
tic.clearlog() # clear log
tic("RF: Basic") # start clock

# Performing hyperparameter tuning
tuned_rf <- tune_grid(rf_wflow,
                      eclipse_folds,
                      grid = rf_grid,
                      control = control_stack_grid(),
                      metrics = metric_set(accuracy, roc_auc, sensitivity, 
                                           specificity, precision, f_meas))

toc(log = TRUE)

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_rf <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

save(tuned_rf, tictoc_rf, file = here("stage_1/results/tuned_rf.rda"))

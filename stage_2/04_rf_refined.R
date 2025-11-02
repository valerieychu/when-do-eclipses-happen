# STAT 301-3
# Final Project
# Stage 2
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
load(here("stage_2/results/eclipse_split.rda"))
load(here("stage_2/results/eclipse_folds.rda"))
load(here("stage_2/results/recipe_basic.rda"))

# parallel processing
registerDoMC(cores = parallel::detectCores(logical = TRUE))

# handle common conflicts
tidymodels_prefer()


# NOTES:
# In stage_1, 04_rf, we made this model. Let's refine it.
# Determine hyperparameters
load(here("stage_1/results/tuned_rf.rda"))
tuned_rf |> show_best(metric = "roc_auc")
autoplot(tuned_rf)
# rf_grid
# Lowest ROC AUCs: mtry is 30, 30, 30, 22, 30. Let's tune from 1 to 56
# Lowest ROC AUCs: min_n is 1, 2, 4, 1, 6. Let's Tune from 1 to 10.

set.seed(234)
# model spec
rf_spec <- 
  rand_forest(min_n = tune(), 
              mtry = tune()) %>%
  set_engine("ranger") %>% 
  set_mode("classification")

# define workflow
rf_wflow <- workflow() |> 
  add_model(rf_spec) |> 
  add_recipe(recipe_basic_trees)

# Define hyperparameter grid 
rf_params <- extract_parameter_set_dials(rf_spec) |> 
  update(mtry = mtry(range = c(1, 56))) |> 
  update(min_n = min_n(range = c(1, 10)))

rf_grid <- grid_latin_hypercube(rf_params, size = 50)

# tune/fit workflow/model ----
tic.clearlog() # clear log
tic("RF: refined") # start clock

# Performing hyperparameter tuning
tuned_rf_refined <- tune_grid(rf_wflow,
                      eclipse_folds,
                      grid = rf_grid,
                      control = control_stack_grid(),
                      metrics = metric_set(accuracy, roc_auc, sensitivity, 
                                           specificity, precision, f_meas))

toc(log = TRUE)

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_rf_refined <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

save(tuned_rf_refined, tictoc_rf_refined, 
     file = here("stage_2/results/tuned_rf_refined.rda"))

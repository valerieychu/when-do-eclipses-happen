# STAT 301-3
# Final Project
# Stage 1
# Elastic Net Model

# load packages ----
library(tidyverse)
library(tidymodels)
library(here)
library(tictoc)
library(stacks)
library(doMC)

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


# Elastic Net Model

set.seed(301)
# model specifications
en_mod <- logistic_reg(mixture = tune(),
                     penalty = tune()) |> 
  set_engine("glmnet") |> 
  set_mode("classification")

# define workflow
en_wflow <- 
  workflow() |> 
  add_model(en_mod) |> 
  add_recipe(recipe_basic)

# start timer
tic.clearlog() # clear log
tic("Elastic net: Basic") # start clock

# fit workflow
en_params <- hardhat::extract_parameter_set_dials(en_mod) |> 
  update(mixture = mixture(c(0, 1))) |> 
  update(penalty = penalty(c(-10, 0)))

# update it to include lasso

en_grid <- grid_regular(en_params, levels = 7)

tuned_en <- tune_grid(en_wflow,
                      eclipse_folds,
                      grid = en_grid,
                      control = control_stack_grid(),
                      metrics = metric_set(accuracy, roc_auc, sensitivity, 
                                           specificity, precision, f_meas))

toc(log = TRUE)


# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_en <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

save(tuned_en, tictoc_en, file = here("stage_1/results/tuned_en.rda"))


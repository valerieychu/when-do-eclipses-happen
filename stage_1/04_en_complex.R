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
load(here("stage_1/results/recipe_complex.rda"))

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
en_wflow_complex <- 
  workflow() |> 
  add_model(en_mod) |> 
  add_recipe(recipe_complex)

# start timer
tic.clearlog() # clear log
tic("Elastic net: Complex") # start clock

# hyperparameter tuning values ----
en_params <- hardhat::extract_parameter_set_dials(en_mod) |> 
  update(mixture = mixture(c(0, 1))) |> 
  update(penalty = penalty(c(-10, 0)))

recipe_param <- hardhat::extract_parameter_set_dials(recipe_complex) |> 
  update(num_comp = num_comp(range = c(1, 10)))

all_params <- bind_rows(en_params, recipe_param)

en_grid <- grid_latin_hypercube(all_params, size = 50)

# fit workflows/models ----

tuned_en_complex <- tune_grid(en_wflow_complex,
                      eclipse_folds,
                      grid = en_grid,
                      control = control_stack_grid(),
                      metrics = metric_set(accuracy, roc_auc, sensitivity, 
                                           specificity, precision, f_meas))

toc(log = TRUE)


# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_en_complex <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

save(tuned_en_complex, tictoc_en_complex, 
     file = here("stage_1/results/tuned_en_complex.rda"))


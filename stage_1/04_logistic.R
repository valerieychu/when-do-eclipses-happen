# STAT 301-3
# Final Project
# Stage 1
# Logistic Model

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

# Logistic model

set.seed(301)
# model spec
logistic_spec <- 
  logistic_reg() |> 
  set_mode("classification") |> 
  set_engine("glm")

# define workflow
logistic_workflow <- 
  workflow() |> 
  add_model(logistic_spec) |> 
  add_recipe(recipe_basic)

# tune/fit workflow/model ----
tic.clearlog() # clear log
tic("Logistic: Basic") # start clock

# tuning code in here
fit_logistic <- 
  fit_resamples(logistic_workflow, 
                resamples = eclipse_folds,
                control = control_stack_resamples(),
                metrics = metric_set(accuracy, roc_auc, sensitivity, 
                                     specificity, precision, f_meas))

toc(log = TRUE)

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_logistic <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

save(fit_logistic, tictoc_logistic, file = here("stage_1/results/fit_logistic.rda"))


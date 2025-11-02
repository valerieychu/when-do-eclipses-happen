# STAT 301-3
# Final Project
# Stage 1
# Baseline Model

# load packages ----
library(tidyverse)
library(tidymodels)
library(here)
library(tictoc)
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

# Null Model
null_spec <- null_model() %>% 
  set_engine("parsnip") %>% 
  set_mode("classification") 

null_workflow <- workflow() %>% 
  add_model(null_spec) %>% 
  add_recipe(recipe_basic)

tic.clearlog() # clear log
tic("NULL: Basic") # start clock

fit_null <- null_workflow |> 
  fit_resamples(
    resamples = eclipse_folds, 
    control = control_resamples(save_workflow = TRUE),
    metrics = metric_set(accuracy, roc_auc, sensitivity, 
                         specificity, precision, f_meas)
  )

toc(log = TRUE)

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_null <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

save(fit_null, tictoc_null, file = here("stage_1/results/fit_null.rda"))


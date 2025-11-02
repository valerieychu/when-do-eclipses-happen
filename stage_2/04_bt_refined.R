# STAT 301-3
# Final Project
# Stage 2
# Boosted Tree Model 

### HYPERPARAMETERS WILL BE TUNED HERE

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
# In stage_1, 04_bt, we made this model. Let's refine it.
# Determine hyperparameters
load(here("stage_1/results/tuned_bt.rda"))
tuned_bt |> show_best(metric = "roc_auc")
autoplot(tuned_bt)
# bt_grid
# Highest ROC AUCs: mtry is 56. 56, 42, 42, 56. Let's tune from 42 to 56
# Highest ROC AUCs: min_n is 1, 2, 2, 1, 4. Let's Tune from 1 to 10.
# Highest ROC AUCs: learn_rate is 0.631. Tune from -2 to -0.2 


## Boosted Tree Model ----

set.seed(234)
# model specifications ----

# boosted tree
bt_spec <- boost_tree(mode = "classification", 
                      min_n = tune(),
                      mtry = tune(), 
                      learn_rate = tune(), 
                      trees = tune()) |> 
  set_engine("xgboost")

# define workflows ----
bt_workflow <- workflow() |> 
  add_model(bt_spec) |> 
  add_recipe(recipe_basic_trees)

# start timer
tic.clearlog() # clear log
tic("Boosted tree: refined") # start clock

# hyperparameter tuning values ----
bt_params <- hardhat::extract_parameter_set_dials(bt_spec) |> 
  update(mtry = mtry(range = c(42, 56))) |> 
  update(min_n = min_n(range = c(1, 10))) |> 
  update(learn_rate = learn_rate(range = c(-2, -0.2))) |> 
  update(trees = trees(range = c(50, 2000)))

bt_grid <- grid_latin_hypercube(bt_params, size = 10)

# fit workflows/models ----
tuned_bt_refined <- tune_grid(bt_workflow,
                      eclipse_folds,
                      grid = bt_grid,
                      control = control_stack_grid(),
                      metrics = metric_set(accuracy, roc_auc, sensitivity, 
                                           specificity, precision, f_meas))


toc(log = TRUE)


# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_bt_refined <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# write out results (fitted/trained workflows) ----
save(tuned_bt_refined, tictoc_bt_refined, 
     file = here("stage_2/results/tuned_bt_refined.rda"))


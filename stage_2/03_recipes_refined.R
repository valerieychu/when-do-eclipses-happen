# STAT 301-3
# Final Project
# Stage 2
# Recipes

# load packages
library(tidyverse)
library(tidymodels)
library(here)

# handle common conflicts
tidymodels_prefer()


# Load Dataset
load(here("data/eclipse.rda"))
load(here("stage_2/results/eclipse_split.rda"))
load(here("stage_2/results/eclipse_folds.rda"))
load(here("stage_2/results/eclipse_train.rda"))

### Basic Recipe ----

## non-trees
recipe_basic <- recipe(daytime_nighttime ~ ., data = eclipse_train) |> 
  step_rm(catalog_number, path_width_km, normalized_path_width, eii,
          central_duration, central_duration_seconds, normalized_duration) |> 
  step_impute_mean(all_numeric_predictors()) |> 
  step_impute_mode(all_nominal_predictors()) |> 
  step_other(all_nominal_predictors(), threshold = 0.05) |> 
  step_novel(all_nominal_predictors()) |> 
  step_dummy(all_nominal_predictors()) |> 
  step_nzv(all_predictors()) |> 
  step_normalize(all_numeric_predictors())

prep(recipe_basic) |> 
  bake(new_data = NULL)

## trees
recipe_basic_trees <- recipe(daytime_nighttime ~ ., data = eclipse_train) |> 
  step_rm(catalog_number, path_width_km, normalized_path_width, eii,
          central_duration, central_duration_seconds, normalized_duration) |> 
  step_impute_mean(all_numeric_predictors()) |> 
  step_impute_mode(all_nominal_predictors()) |> 
  step_other(all_nominal_predictors(), threshold = 0.05) |> 
  step_novel(all_nominal_predictors()) |> 
  step_dummy(all_nominal_predictors(), one_hot = TRUE) |> 
  step_nzv(all_predictors()) |> 
  step_normalize(all_numeric_predictors())

prep(recipe_basic_trees) |> 
  bake(new_data = NULL)

## Save everything ----
save(recipe_basic, recipe_basic_trees, file = here("stage_2/results/recipe_basic.rda"))


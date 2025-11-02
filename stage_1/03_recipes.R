# STAT 301-3
# Final Project
# Recipes

# load packages
library(tidyverse)
library(tidymodels)
library(here)

# handle common conflicts
tidymodels_prefer()


# Load Dataset
load(here("data/eclipse.rda"))
load(here("stage_1/results/eclipse_split.rda"))
load(here("stage_1/results/eclipse_folds.rda"))
load(here("stage_1/results/eclipse_train.rda"))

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
save(recipe_basic, recipe_basic_trees, file = here("stage_1/results/recipe_basic.rda"))

# step_rm()
# In 01_initial_data_checks, we saw that there is missingness in 8 variables. 
# 6 variables have more than 20% missingness, 
  # so it makes more sense to remove rather than impute them.
# The factor variables have reasonable factor levels, so there is no need to remove them.
# We're also removing the id variable, catalog_number

### Complex Recipe ----

## non-trees
recipe_complex <- recipe(daytime_nighttime ~ ., data = eclipse_train) |> 
  step_rm(catalog_number) |> 
  step_impute_linear(central_duration, central_duration_seconds, normalized_duration,
                     impute_with = imp_vars(eclipse_magnitude)) |> 
  step_impute_linear(path_width_km, normalized_path_width, eii, 
                     impute_with = imp_vars(sun_altitude, visibility_score)) |> 
  step_impute_mean(all_numeric_predictors()) |> 
  step_impute_mode(all_nominal_predictors()) |> 
  step_other(all_nominal_predictors(), threshold = 0.05) |> 
  step_novel(all_nominal_predictors()) |> 
  step_dummy(all_nominal_predictors()) |> 
  step_YeoJohnson(eclipse_time_hour) |> 
  step_nzv(all_predictors()) |> 
  step_corr(all_predictors(), threshold = 0.9) |> 
  step_normalize(all_numeric_predictors()) |> 
  step_pca(all_predictors(), num_comp = tune())

prep(recipe_complex) |> 
  bake(new_data = NULL)

## trees
recipe_complex_trees <- recipe(daytime_nighttime ~ ., data = eclipse_train) |> 
  step_rm(catalog_number) |> 
  step_impute_linear(central_duration, central_duration_seconds, normalized_duration,
                     impute_with = imp_vars(eclipse_magnitude)) |> 
  step_impute_linear(path_width_km, normalized_path_width, eii, 
                     impute_with = imp_vars(sun_altitude, visibility_score)) |> 
  step_impute_mean(all_numeric_predictors()) |> 
  step_impute_mode(all_nominal_predictors()) |> 
  step_other(all_nominal_predictors(), threshold = 0.05) |> 
  step_novel(all_nominal_predictors()) |> 
  step_dummy(all_nominal_predictors(), one_hot = TRUE) |> 
  step_YeoJohnson(eclipse_time_hour) |> 
  step_nzv(all_predictors()) |> 
  step_corr(all_predictors(), threshold = 0.9) |> 
  step_normalize(all_numeric_predictors()) |> 
  step_pca(all_predictors(), num_comp = tune())

prep(recipe_complex_trees) |> 
  bake(new_data = NULL)

## Save everything ----
save(recipe_complex, recipe_complex_trees, file = here("stage_1/results/recipe_complex.rda"))

# path_width_km and normalized_path_width imp with sun_altitude and visibility score
# central_duration, central_duration_seconds, and normalized_duration imp with eclipse_magnitude
# eii imp with sun_altitude and visibility score

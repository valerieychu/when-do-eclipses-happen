# STAT 301-3
# Final Project
# Stage 2
# Data Split

# load packages
library(tidyverse)
library(tidymodels)
library(here)

# handle common conflicts
tidymodels_prefer()


# Load Dataset
load(here("data/eclipse.rda"))


# split the data
# set seed for random split
set.seed(234)
eclipse_split <- eclipse |> 
  initial_split(prop = 0.75, strata = daytime_nighttime)
eclipse_train <- training(eclipse_split)
eclipse_test <- testing(eclipse_split)


# fold the data
eclipse_folds <- vfold_cv(eclipse_train, v = 10, repeats = 5,
                          strata = daytime_nighttime)


# save to results
save(eclipse_split, file = here("stage_2/results/eclipse_split.rda"))
save(eclipse_train, file = here("stage_2/results/eclipse_train.rda"))
save(eclipse_test, file = here("stage_2/results/eclipse_test.rda"))
save(eclipse_folds, file = here("stage_2/results/eclipse_folds.rda"))




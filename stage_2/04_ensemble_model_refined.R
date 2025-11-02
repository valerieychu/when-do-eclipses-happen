# STAT 301-3
# Final Project
# Stage 2
# Training refined ensemble model 

# boosted tree (refined)
# random forest (refined)
# nn (refined)

# load package(s) ----
library(tidymodels)
library(tidyverse)
library(here)
library(tictoc)
library(stacks)

# handle common conflicts
tidymodels_prefer()

# load candidate model info ----
load(here("stage_2/results/tuned_bt_refined.rda"))
load(here("stage_2/results/tuned_rf_refined.rda"))
load(here("stage_2/results/tuned_nn_refined.rda"))

# DON'T USE PARALLEL PROCESSING WITH STACKING

# create data stack ----
tic.clearlog() 
tic("Ensemble: refined")

eclipse_stack <- 
  stacks() |> 
  add_candidates(tuned_bt_refined) |> 
  add_candidates(tuned_rf_refined) |> 
  add_candidates(tuned_nn_refined) 

blend_penalty <- c(10^(-6:-1), 0.5, 1, 1.5, 2)

set.seed(301)
eclipse_blend_refined <-
  eclipse_stack |> 
  blend_predictions(penalty = blend_penalty)

eclipse_model_refined <-
  eclipse_blend_refined |> 
  fit_members()

toc(log = TRUE)

time_log <- tic.log(format = FALSE)

tictoc_ensemble_refined <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

save(eclipse_blend_refined, tictoc_ensemble_refined, eclipse_model_refined,
     file = here("stage_2/results/eclipse_model_refined.rda"))


# member weights
bt_mem <- 
  eclipse_blend_refined |> 
  collect_parameters("tuned_bt_refined") |> 
  filter(coef != 0) |> 
  select(member, coef)

nn_mem <- 
  eclipse_blend_refined |> 
  collect_parameters("tuned_nn_refined") |> 
  filter(coef != 0) |> 
  select(member, coef)

rf_mem <- 
  eclipse_blend_refined |> 
  collect_parameters("tuned_rf_refined") |> 
  filter(coef != 0) |> 
  select(member, coef)

mem_weight_refined <- 
  bt_mem |> 
  bind_rows(list(nn_mem, rf_mem))

# save out
save(mem_weight_refined, file = "stage_2/results/mem_weights_refined.rda")

autoplot(eclipse_blend_refined) +
  theme_minimal() +
  labs(x = "Penalty", y = "Mean")

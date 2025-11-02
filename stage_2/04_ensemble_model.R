# STAT 301-3
# Final Project
# Stage 2
# Ensemble Model

# boosted tree
# random forest
# nn

# load package(s) ----
library(tidymodels)
library(tidyverse)
library(here)
library(tictoc)
library(stacks)

# handle common conflicts
tidymodels_prefer()

# load candidate model info ----
load(here("stage_1/results/tuned_bt.rda"))
load(here("stage_1/results/tuned_rf.rda"))
load(here("stage_1/results/tuned_nn.rda"))

# DON'T USE PARALLEL PROCESSING WITH STACKING

# create data stack ----
tic.clearlog() 
tic("Ensemble: Basic rec")

eclipse_stack <- 
  stacks() |> 
  add_candidates(tuned_bt) |> 
  add_candidates(tuned_rf) |> 
  add_candidates(tuned_nn) 

blend_penalty <- c(10^(-6:-1), 0.5, 1, 1.5, 2)

set.seed(301)
eclipse_blend <-
  eclipse_stack |> 
  blend_predictions(penalty = blend_penalty)

eclipse_model <-
  eclipse_blend |> 
  fit_members()

toc(log = TRUE)

time_log <- tic.log(format = FALSE)

tictoc_ensemble <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

save(eclipse_blend, tictoc_ensemble, eclipse_model,
     file = here("stage_2/results/eclipse_model.rda"))

# member weights
bt_mem <- 
  eclipse_blend |> 
  collect_parameters("tuned_bt") |> 
  filter(coef != 0) |> 
  select(member, coef)

nn_mem <- 
  eclipse_blend |> 
  collect_parameters("tuned_nn") |> 
  filter(coef != 0) |> 
  select(member, coef)

mem_weight <- 
  bt_mem |> 
  bind_rows(nn_mem)

# save out
save(mem_weight, file = "stage_2/results/mem_weights.rda")

autoplot(eclipse_blend) +
  theme_minimal() +
  labs(x = "Penalty", y = "Mean")

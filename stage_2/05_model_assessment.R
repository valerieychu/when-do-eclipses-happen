# Model assessment ---- Final Project Stat 301-3

# load libraries
library(tidyverse)
library(tidymodels)
library(here)

# load fitted models

load(here("stage_2/results/tuned_bt_refined.rda"))
load(here("stage_2/results/tuned_rf_refined.rda"))
load(here("stage_2/results/tuned_nn_refined.rda"))


metrics <- 
  as_workflow_set(
    "Boosted tree refined" = tuned_bt_refined,
    "Random forest refined" = tuned_rf_refined,
    "Neural network refined" = tuned_nn_refined
  ) |> 
  collect_metrics() |> 
  filter(.metric == "roc_auc") |> 
  group_by(wflow_id) |> 
  slice_max(mean) |> 
  select(wflow_id, .metric, mean, std_err)

# Ensure metrics are in the same order as models in the tibble
metrics <- metrics %>%
  arrange(match(wflow_id, c("Boosted tree refined",
                            "Random forest refined",
                            "Neural network refined")))


att2_results <- tibble(
  model = c("Boosted tree refined",
            "Random forest refined",
            "Neural network refined"),
  metric = "ROC AUC",
  runtime = c(tictoc_bt_refined |> pull(runtime),
              tictoc_rf_refined|> pull(runtime),
              tictoc_nn_refined |>  pull(runtime)),
  mean = metrics$mean,
  std_err = metrics$std_err) |> 
  arrange(desc(mean)) |> 
  select(model, metric, mean, runtime, std_err)

# save out
save(att2_results, file = here("stage_2/results/att2_results_table.rda"))


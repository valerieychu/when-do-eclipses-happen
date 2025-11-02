# Fit and assess trained ensemble model

# Load package(s) ----
library(tidymodels)
library(tidyverse)
library(here)
library(stacks)

# Handle common conflicts
tidymodels_prefer()

# Load testing data
load(here("stage_1/results/eclipse_test.rda"))

# Load trained ensemble model info
load(here("stage_2/results/eclipse_model.rda"))

# Assess trained ensemble model
eclipse_pred <- 
  eclipse_test |> 
  select(daytime_nighttime) |> 
  bind_cols(predict(eclipse_model, eclipse_test, type = "prob"))

eclipse_pred_class <- 
  eclipse_test |> 
  select(daytime_nighttime) |> 
  bind_cols(predict(eclipse_model, eclipse_test, type = "class"))

# save out
save(eclipse_pred, eclipse_pred_class, 
     file = "stage_2/results/eclipse_pred.rda")

# say we are concerned with whether or not it's a solar eclipse

# prob
pred_roc_auc <- 
  roc_auc(
  eclipse_pred |> select(-.pred_Nighttime),
  truth = daytime_nighttime,
  contains(".pred_")) |> 
  mutate(model="ensemble") |> 
  select(model, .metric, .estimator, .estimate)

# class
pred_accuracy <- 
  accuracy(eclipse_pred_class, 
         truth = daytime_nighttime,
         contains(".pred_"))

pred_conf <- 
  conf_mat(eclipse_pred_class, 
           truth = daytime_nighttime, 
           contains(".pred_"))

# save out
save(pred_roc_auc, pred_accuracy, pred_conf,
     file = "stage_2/results/eclipse_metrics.rda")

# member predictions
member_pred_class <-
  eclipse_test |> 
  select(daytime_nighttime) |> 
  bind_cols(
    predict(
      eclipse_model,
      eclipse_test,
      type = "class",
      members = TRUE
    )
  )

member_pred_class_prob <-
  eclipse_test |> 
  select(daytime_nighttime) |> 
  bind_cols(
    predict(
      eclipse_model,
      eclipse_test,
      type = "prob",
      members = TRUE
    )
  )

# Evaluating roc auc of each model
member_roc_auc <- 
  member_pred_class_prob |> 
  select(starts_with(".pred_Daytime")) |> 
  map(roc_auc_vec, truth = member_pred_class_prob$daytime_nighttime) |> 
  as_tibble() |> 
  rename(ensemble = .pred_Daytime) |> 
  pivot_longer(c(everything()))

# save out
save(member_pred_class, member_pred_class_prob, member_roc_auc,
     file = "stage_2/results/eclipse_mem_pred.rda")

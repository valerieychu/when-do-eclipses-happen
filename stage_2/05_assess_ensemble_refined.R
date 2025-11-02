# Fit and assess trained ensemble model

# Load package(s) ----
library(tidymodels)
library(tidyverse)
library(here)
library(stacks)

# Handle common conflicts
tidymodels_prefer()

# Load testing data
load(here("stage_2/results/eclipse_test.rda"))

# Load trained ensemble model info
load(here("stage_2/results/eclipse_model_refined.rda"))

# Assess trained ensemble model
eclipse_pred_refined <- 
  eclipse_test |> 
  select(daytime_nighttime) |> 
  bind_cols(predict(eclipse_model_refined, eclipse_test, type = "prob"))

eclipse_pred_class_refined <- 
  eclipse_test |> 
  select(daytime_nighttime) |> 
  bind_cols(predict(eclipse_model_refined, eclipse_test, type = "class"))

# save out
save(eclipse_pred_refined, eclipse_pred_class_refined, 
     file = "stage_2/results/eclipse_pred_refined.rda")

# say we are concerned with whether or not it's a solar eclipse

# prob
pred_roc_auc_refined <- 
  roc_auc(
  eclipse_pred_refined |> select(-.pred_Nighttime),
  truth = daytime_nighttime,
  contains(".pred_")
) |> 
  mutate(model="refined ensemble") |> 
  select(model, .metric, .estimator, .estimate)

# curve
roc_curve(eclipse_pred_refined |> select(-.pred_Nighttime),
          truth = daytime_nighttime) |> 
  autoplot()

# class
pred_accuracy_refined <- 
  accuracy(eclipse_pred_class_refined, 
         truth = daytime_nighttime,
         contains(".pred_"))

pred_conf_refined <- 
  conf_mat(eclipse_pred_class_refined, 
           truth = daytime_nighttime, 
           contains(".pred_"))

# save out
save(pred_roc_auc_refined, pred_accuracy_refined, pred_conf_refined,
     file = "stage_2/results/eclipse_metrics_refined.rda")

# member predictions
member_pred_class_refined <-
  eclipse_test |> 
  select(daytime_nighttime) |> 
  bind_cols(
    predict(
      eclipse_model_refined,
      eclipse_test,
      type = "class",
      members = TRUE
    )
  )

member_pred_class_prob_refined <-
  eclipse_test |> 
  select(daytime_nighttime) |> 
  bind_cols(
    predict(
      eclipse_model_refined,
      eclipse_test,
      type = "prob",
      members = TRUE
    )
  )

# Evaluating roc auc of each model
member_roc_auc_refined <- 
  member_pred_class_prob_refined |> 
  select(starts_with(".pred_Daytime")) |> 
  map(roc_auc_vec, truth = member_pred_class_prob_refined$daytime_nighttime) |> 
  as_tibble() |> 
  rename(ensemble = .pred_Daytime) |> 
  pivot_longer(c(everything()))

# save out
save(member_pred_class_refined, member_pred_class_prob_refined, member_roc_auc_refined,
     file = "stage_2/results/eclipse_mem_pred_refined.rda")

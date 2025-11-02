# STAT 301-3
# Final Project
# Stage 2
# Initial Setup

# load packages ----
library(tidyverse)
library(tidymodels)
library(themis)
library(here)

# handle common conflicts
tidymodels_prefer()



# Before we start with model refinement, let's look at some of the results from 
  # our model analysis of stage 1:

load("stage_1/results/att1_results_table.rda")
att1_results

# These are the top performing models
# Boosted Tree: roc_auc = 0.997
# Random Forest: roc_auc = 0.997
# Neural Network: roc_auc = 0.992
# SVM Poly: roc_auc = 0.984
# Neural Network Complex: roc_auc = 0.981
# SVM Poly Complex: roc_auc = 0.980
# SVM Radial: roc_auc = 0.974
# Random Forest Complex: roc_auc = 0.972

# From these results, we can see that our top performing models are the bt, rf, nn, and svm poly
# We can also see that the models which used feature engineering performed worse. 
# So in Stage 2, we will proceed with the four top performing models and a basic recipe. 




# Target Variable: daytime_nighttime (whether eclipse occurs during day or night)

# load data
# The data cleaning we did in stage 1 produced high ROC_AUCs, so let's use it for stage 2 as well.
load(here("data/eclipse.rda"))




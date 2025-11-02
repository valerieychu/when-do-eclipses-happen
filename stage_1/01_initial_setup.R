# Initial Setup ----
# Initial data checks & data splitting

# load packages ----
library(tidyverse)
library(tidymodels)
library(themis)
library(here)

# handle common conflicts
tidymodels_prefer()

# target variable: daytime_nighttime (whether eclipse occurs during day or night)

# load data
eclipse <- read_csv(here("data/eclipse.csv")) |> 
  janitor::clean_names() |> 
  select(-c(duration_in_seconds, longitude, latitude, calendar_date, date_time)) |> 
  # all values duration_in_seconds are NA, 
  # longitude and latitude are the same as eclipse_longitude and eclipse_latitude
  mutate(path_width_km = as.numeric(na_if(path_width_km, "-")),
         central_duration = as.numeric(str_extract(central_duration, "\\d+(?=m)")) * 60 + 
                        as.numeric(str_extract(central_duration, "\\d+(?=s)")),
         across(where(is.character), as.factor),
         eclipse_time_hour = hour(eclipse_time),
         eclipse_time_minutes = minute(eclipse_time),
         eclipse_time_seconds = second(eclipse_time)) |> 
  select(-eclipse_time) # remove since we already extracted the H, M, S from it.


# save out cleaned data
save(eclipse, file = here("data/eclipse.rda"))

# EDA
eclipse |> 
  ggplot(aes(daytime_nighttime)) + geom_bar()

eclipse |> 
  group_by(daytime_nighttime) |> 
  summarise(count = n())

# distribution of target variable is ok --> no significant imbalances
# no need to upsample/ downsample

eclipse |> 
  select(where(is.numeric))|> 
  cor(use = "pairwise.complete.obs") |> 
  ggcorrplot::ggcorrplot()

# a lot of variables are highly correlated so we might have to step_corr later

### Data quality check ----
# How many variables and observations do you have? 
glimpse(eclipse)


# How many categorical variables, numerical variables, and id variables or other special variable types are there?
skimr::skim_without_charts(eclipse)
  
  # There is one id variable called `catalog number`.


# Are there any missingness issues? 

naniar::miss_var_summary(eclipse)
  # Yes, there is some missingness in some of our predictor variables. 

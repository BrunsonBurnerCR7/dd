# Bank Marketing Classification Project

## Overview
This project predicts whether a bank client will subscribe to a term deposit (`y`: `yes`/`no`) using five classification models in R:

1. Logistic Regression (GLM)
2. Pruned Decision Tree (`rpart`)
3. Random Forest (`randomForest`)
4. Radial-Kernel Support Vector Machine (`e1071`)
5. Deep Learning Neural Network (`torch`)

## Files
- `phones.R`: Main R script for data cleaning, 80/20 train-test splitting (`set.seed(123)`), model training, evaluation, and generating 5 visualizations.
- `project` / `project.csv`: Bank marketing dataset (41,188 rows, 21 columns).

## Required Packages
- `pROC`, `rpart`, `rpart.plot`, `randomForest`, `e1071`, `torch`, `ggplot2`
  *(Missing packages are installed automatically when running `phones.R`; on first run, `torch` also downloads its R backend via `install_torch()`.)*

## How to Run
1. Open RStudio and set your working directory to this folder:
   ```r
   setwd("path/to/dd")
   ```
2. Run the script:
   ```r
   source("phones.R")
   ```
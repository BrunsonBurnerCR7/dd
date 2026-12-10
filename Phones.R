#Project
# 1. Identify dataset file
file_name <- if (file.exists("project.csv")) "project.csv" else "project"

# 2. Clean outer quotes & load into 21 columns
raw_text <- readLines(file_name)
clean_text <- gsub("^\"|\"$", "", raw_text)
clean_text <- gsub("\"\"", "\"", clean_text)
bank_raw <- read.csv(text = clean_text, sep = ";", stringsAsFactors = FALSE)

# 3. Check dimensions and target outcome distribution
cat("--- Dataset Dimensions (Rows, Columns) ---\n")
print(dim(bank_raw))

cat("\n--- Target Outcome Distribution ('y') ---\n")
print(table(bank_raw$y))

# Convert categorical character features into factors
cat_cols <- names(bank_raw)[sapply(bank_raw, is.character)]
bank_clean <- bank_raw
bank_clean[cat_cols] <- lapply(bank_clean[cat_cols], as.factor)

# Create binary numeric target variable (0 = no, 1 = yes)
bank_clean$y_num <- ifelse(bank_clean$y == "yes", 1, 0)

# Set seed for 100% reproducible results
set.seed(123)

# 80/20 Stratified Train/Test Split
train_idx <- sample(seq_len(nrow(bank_clean)), size = 0.8 * nrow(bank_clean))
train_data <- bank_clean[train_idx, ]
test_data <- bank_clean[-train_idx, ]

# Load evaluation package silently
suppressMessages({
  if (!require("pROC")) install.packages("pROC")
  library(pROC)
})

# Fit Logistic Regression model (excluding numeric y_num from predictors)
glm_model <- glm(y ~ . - y_num, data = train_data, family = binomial)

# Predict probabilities on test set
glm_probs <- predict(glm_model, newdata = test_data, type = "response")

# Convert probabilities to class predictions (0.5 threshold)
glm_preds <- ifelse(glm_probs > 0.5, "yes", "no")

# Evaluate Confusion Matrix, Accuracy, and AUC
glm_cm <- table(Actual = test_data$y, Predicted = glm_preds)
glm_acc <- sum(diag(glm_cm)) / sum(glm_cm)
glm_auc <- auc(roc(test_data$y_num, glm_probs, quiet = TRUE))

# Model One
print(glm_cm)
cat(sprintf("GLM Accuracy: %.2f%%\n", glm_acc * 100))
cat(sprintf("GLM AUC: %.4f\n\n", glm_auc))

# Fit full classification tree using rpart
suppressMessages({
  if (!require("rpart")) install.packages("rpart")
  library(rpart)
})

dt_model <- rpart(y ~ . - y_num, data = train_data, method = "class")

# Prune tree using optimal complexity parameter (cp) from cross-validation
best_cp <- dt_model$cptable[which.min(dt_model$cptable[, "xerror"]), "CP"]
dt_pruned <- prune(dt_model, cp = best_cp)

# Predict probabilities and classes on test set
dt_probs <- predict(dt_pruned, newdata = test_data, type = "prob")[, "yes"]
dt_preds <- predict(dt_pruned, newdata = test_data, type = "class")

dt_cm <- table(Actual = test_data$y, Predicted = dt_preds)
dt_acc <- sum(diag(dt_cm)) / sum(dt_cm)
dt_auc <- auc(roc(test_data$y_num, dt_probs, quiet = TRUE))

print(dt_cm)
cat(sprintf("Decision Tree Accuracy: %.2f%%\n", dt_acc * 100))
cat(sprintf("Decision Tree AUC: %.4f\n\n", dt_auc))

suppressMessages({
  if (!require("randomForest")) install.packages("randomForest")
  library(randomForest)
})

# Train Random Forest with 100 trees
rf_model <- randomForest(y ~ . - y_num, data = train_data, ntree = 100, importance = TRUE)

rf_probs <- predict(rf_model, newdata = test_data, type = "prob")[, "yes"]
rf_preds <- predict(rf_model, newdata = test_data, type = "response")

rf_cm <- table(Actual = test_data$y, Predicted = rf_preds)
rf_acc <- sum(diag(rf_cm)) / sum(rf_cm)
rf_auc <- auc(roc(test_data$y_num, rf_probs, quiet = TRUE))

print(rf_cm)
cat(sprintf("Random Forest Accuracy: %.2f%%\n", rf_acc * 100))
cat(sprintf("Random Forest AUC: %.4f\n\n", rf_auc))


suppressMessages({
  if (!require("e1071")) install.packages("e1071")
  library(e1071)
})

# Sample a representative 5,000-row subset so radial SVM trains quickly
set.seed(123)
svm_train_sample <- train_data[sample(seq_len(nrow(train_data)), 5000), ]

svm_model <- svm(y ~ . - y_num, data = svm_train_sample, probability = TRUE, kernel = "radial")

svm_pred_obj <- predict(svm_model, newdata = test_data, probability = TRUE)
svm_probs <- attr(svm_pred_obj, "probabilities")[, "yes"]
svm_preds <- factor(svm_pred_obj, levels = levels(test_data$y))

svm_cm <- table(Actual = test_data$y, Predicted = svm_preds)
svm_acc <- sum(diag(svm_cm)) / sum(svm_cm)
svm_auc <- auc(roc(test_data$y_num, svm_probs, quiet = TRUE))


print(svm_cm)
cat(sprintf("SVM Accuracy: %.2f%%\n", svm_acc * 100))
cat(sprintf("SVM AUC: %.4f\n\n", svm_auc))


results_summary <- data.frame(
  Model = c("Logistic Regression (GLM)", "Pruned Decision Tree", "Random Forest", "Support Vector Machine"),
  Accuracy_Pct = round(c(glm_acc, dt_acc, rf_acc, svm_acc) * 100, 2),
  AUC = round(c(glm_auc, dt_auc, rf_auc, svm_auc), 4)
)


print(results_summary)
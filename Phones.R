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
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

# 80/20 Random Train/Test Split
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

# Model 1: Logistic Regression
cat("\n--- Logistic Regression (GLM) ---\n")
print(glm_cm)
cat(sprintf("Accuracy: %.2f%% | AUC: %.4f\n", glm_acc * 100, glm_auc))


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

# Model 2: Pruned Decision Tree
cat("\n--- Pruned Decision Tree ---\n")
print(dt_cm)
cat(sprintf("Accuracy: %.2f%% | AUC: %.4f\n", dt_acc * 100, dt_auc))

suppressMessages({
  if (!require("randomForest")) install.packages("randomForest")
  library(randomForest)
})

# Train Random Forest with 100 trees
set.seed(123)
rf_model <- randomForest(y ~ . - y_num, data = train_data, ntree = 100, importance = TRUE)


rf_probs <- predict(rf_model, newdata = test_data, type = "prob")[, "yes"]
rf_preds <- predict(rf_model, newdata = test_data, type = "response")

rf_cm <- table(Actual = test_data$y, Predicted = rf_preds)
rf_acc <- sum(diag(rf_cm)) / sum(rf_cm)
rf_auc <- auc(roc(test_data$y_num, rf_probs, quiet = TRUE))

# Model 3: Random Forest
cat("\n--- Random Forest ---\n")
print(rf_cm)
cat(sprintf("Accuracy: %.2f%% | AUC: %.4f\n", rf_acc * 100, rf_auc))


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

# Model 4: SVM (Radial)
cat("\n--- Support Vector Machine ---\n")
print(svm_cm)
cat(sprintf("Accuracy: %.2f%% | AUC: %.4f\n", svm_acc * 100, svm_auc))

suppressMessages({
  if (!require("torch")) install.packages("torch")
  library(torch)
})
if (!torch_is_installed()) install_torch()

# 1. One-hot encode categorical predictors and standardize (mean 0, sd 1)
x_raw <- model.matrix(y ~ . - y_num - 1, data = bank_clean)
x_mu <- colMeans(x_raw[train_idx, ])
x_sd <- apply(x_raw[train_idx, ], 2, sd); x_sd[x_sd == 0] <- 1
x_all <- sweep(sweep(x_raw, 2, x_mu, "-"), 2, x_sd, "/")
x_train_nn <- x_all[train_idx, ]
x_test_nn  <- x_all[-train_idx, ]
y_train_nn <- bank_clean$y_num[train_idx]

# 2. Split training set into 80% train / 20% validation to track learning curves
set.seed(123)
val_idx <- sample(seq_len(nrow(x_train_nn)), size = 0.2 * nrow(x_train_nn))

x_tr_t <- torch_tensor(x_train_nn[-val_idx, ], dtype = torch_float())
y_tr_t <- torch_tensor(matrix(y_train_nn[-val_idx], ncol = 1), dtype = torch_float())
x_val_t <- torch_tensor(x_train_nn[val_idx, ], dtype = torch_float())
y_val_t <- torch_tensor(matrix(y_train_nn[val_idx], ncol = 1), dtype = torch_float())
x_te_t <- torch_tensor(x_test_nn, dtype = torch_float())

# 3. Define 3-layer Neural Network (Input -> 32 ReLU + Dropout -> 16 ReLU + Dropout -> 1 Logit)
torch_manual_seed(123)
nn_model <- nn_sequential(
  nn_linear(ncol(x_train_nn), 32),
  nn_relu(),
  nn_dropout(0.3),
  nn_linear(32, 16),
  nn_relu(),
  nn_dropout(0.2),
  nn_linear(16, 1)
)

optimizer <- optim_adam(nn_model$parameters, lr = 0.002)

# 4. Train for 25 epochs with mini-batches of 256
epochs <- 25
batch_size <- 256
n_tr <- nrow(x_tr_t)
nn_history_df <- data.frame(Epoch = 1:epochs, Train_Loss = NA, Val_Loss = NA)

for (ep in 1:epochs) {
  nn_model$train()
  perm <- sample(n_tr)
  epoch_losses <- c()
  
  for (start in seq(1, n_tr, by = batch_size)) {
    idx <- perm[start:min(start + batch_size - 1, n_tr)]
    optimizer$zero_grad()
    out <- nn_model(x_tr_t[idx, ])
    loss <- nnf_binary_cross_entropy_with_logits(out, y_tr_t[idx, ])
    loss$backward()
    optimizer$step()
    epoch_losses <- c(epoch_losses, as.numeric(loss$item()))
  }
  
  nn_model$eval()
  with_no_grad({
    val_out <- nn_model(x_val_t)
    val_loss <- nnf_binary_cross_entropy_with_logits(val_out, y_val_t)$item()
  })
  
  nn_history_df$Train_Loss[ep] <- mean(epoch_losses)
  nn_history_df$Val_Loss[ep] <- val_loss
  
  if (ep %% 5 == 0) {
    cat(sprintf("Epoch %2d/%d | Train Loss: %.4f | Val Loss: %.4f\n", ep, epochs, mean(epoch_losses), val_loss))
  }
}

# 5. Predict probabilities & evaluate on test set
nn_model$eval()
with_no_grad({
  nn_probs <- as.numeric(torch_sigmoid(nn_model(x_te_t)))
})
nn_preds <- factor(ifelse(nn_probs > 0.5, "yes", "no"), levels = c("no", "yes"))

nn_cm <- table(Actual = test_data$y, Predicted = nn_preds)
nn_acc <- sum(diag(nn_cm)) / sum(nn_cm)
nn_auc <- auc(roc(test_data$y_num, nn_probs, quiet = TRUE))

# Model 5: Neural Network (Torch)
cat("\n--- Neural Network (Torch) ---\n")
print(nn_cm)
cat(sprintf("Accuracy: %.2f%% | AUC: %.4f\n", nn_acc * 100, nn_auc))

results_summary <- data.frame(
  Model = c("Logistic Regression (GLM)", "Pruned Decision Tree", "Random Forest", "Support Vector Machine", "Deep Learning (Torch)"),
  Accuracy_Pct = round(c(glm_acc, dt_acc, rf_acc, svm_acc, nn_acc) * 100, 2),
  AUC = round(c(glm_auc, dt_auc, rf_auc, svm_auc, nn_auc), 4)
)

# Summary Table
cat("\n--- Model Comparison ---\n")
print(results_summary)

suppressMessages({
  if (!require("ggplot2")) install.packages("ggplot2")
  if (!require("rpart.plot")) install.packages("rpart.plot")
  library(ggplot2)
  library(rpart.plot)
})

# --- PLOT 1: Class Imbalance EDA (Justifies using AUC over Accuracy alone) ---
p1 <- ggplot(bank_clean, aes(x = y, fill = y)) +
  geom_bar(width = 0.55, show.legend = FALSE) +
  geom_text(stat = "count", aes(label = format(after_stat(count), big.mark = ",")), vjust = -0.5, size = 4) +
  scale_fill_manual(values = c("no" = "#4A6FA5", "yes" = "#E07A5F")) +
  labs(
    title = "Target Class Distribution: Term Deposit Subscription",
    subtitle = "Class imbalance (88.7% No vs. 11.3% Yes) motivates ROC-AUC evaluation",
    x = "Subscribed (y)",
    y = "Number of Clients"
  ) +
  theme_minimal(base_size = 13) +
  ylim(0, 41000)

print(p1)

# --- PLOT 2: Pruned Decision Tree (Colorful & Readable) ---
rpart.plot(
  dt_pruned,
  type = 2,
  extra = 104,
  fallen.leaves = TRUE,
  box.palette = "BuGn",
  shadow.col = "gray",
  main = "Pruned Decision Tree for Term Deposit Subscription"
)

# --- PLOT 3: Random Forest Variable Importance (Colorful Top 15) ---
rf_imp <- as.data.frame(importance(rf_model))
rf_imp$Feature <- rownames(rf_imp)
rf_imp_top <- rf_imp[order(rf_imp$MeanDecreaseGini, decreasing = TRUE), ][1:15, ]

p3 <- ggplot(rf_imp_top, aes(x = reorder(Feature, MeanDecreaseGini), y = MeanDecreaseGini, fill = MeanDecreaseGini)) +
  geom_col(show.legend = FALSE) +
  coord_flip() +
  scale_fill_gradient(low = "#74C69D", high = "#1B4332") +
  labs(
    title = "Top 15 Most Important Predictors (Random Forest)",
    subtitle = "Ranked by Mean Decrease in Gini Impurity",
    x = NULL,
    y = "Mean Decrease in Gini"
  ) +
  theme_minimal(base_size = 13)

print(p3)

# --- PLOT 4: Deep Learning Training vs. Validation Loss Curve (Torch) ---
nn_hist_long <- rbind(
  data.frame(Epoch = nn_history_df$Epoch, Split = "Training Loss", Loss = nn_history_df$Train_Loss),
  data.frame(Epoch = nn_history_df$Epoch, Split = "Validation Loss", Loss = nn_history_df$Val_Loss)
)

p4 <- ggplot(nn_hist_long, aes(x = Epoch, y = Loss, color = Split)) +
  geom_line(linewidth = 1.1) +
  geom_point(size = 1.8) +
  scale_color_manual(values = c("Training Loss" = "#2B6CB0", "Validation Loss" = "#DD6B20")) +
  labs(
    title = "Neural Network Training vs. Validation Loss (25 Epochs)",
    subtitle = "Validation loss is flat near Epoch 20 (~0.194) while training loss continues dropping",
    x = "Epoch",
    y = "Binary Cross-Entropy Loss",
    color = NULL
  ) +
  theme_minimal(base_size = 13) +
  theme(legend.position = "top")

print(p4)

# --- PLOT 5: Zoomed Multi-Model ROC Comparison (Clean ggplot2) ---
roc_list <- list(
  "GLM" = roc(test_data$y_num, glm_probs, quiet = TRUE),
  "Decision Tree" = roc(test_data$y_num, dt_probs, quiet = TRUE),
  "Random Forest" = roc(test_data$y_num, rf_probs, quiet = TRUE),
  "SVM (Radial)" = roc(test_data$y_num, svm_probs, quiet = TRUE),
  "Deep Learning" = roc(test_data$y_num, nn_probs, quiet = TRUE)
)

roc_df <- do.call(rbind, lapply(names(roc_list), function(m) {
  r <- roc_list[[m]]
  data.frame(
    Model = sprintf("%s (AUC = %.3f)", m, auc(r)),
    FPR = 1 - r$specificities,
    TPR = r$sensitivities
  )
}))

p5 <- ggplot(roc_df, aes(x = FPR, y = TPR, color = Model)) +
  geom_line(linewidth = 1.1) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "grey60") +
  coord_cartesian(xlim = c(0, 0.45), ylim = c(0.55, 1.0)) +
  scale_color_brewer(palette = "Set1") +
  labs(
    title = "ROC Curve Comparison (Zoomed Top-Left Region)",
    subtitle = "Comparing discrimination across all 5 classification models on the test set",
    x = "False Positive Rate (1 - Specificity)",
    y = "True Positive Rate (Sensitivity)",
    color = NULL
  ) +
  theme_minimal(base_size = 13) +
  theme(
    legend.position = c(0.72, 0.25),
    legend.background = element_rect(fill = alpha("white", 0.85), color = NA)
  )

print(p5)
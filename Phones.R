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
import pandas as pd
import math
import matplotlib.pyplot as plt
import numpy as np
import time

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.linear_model import Lasso, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression

print ("""
Dataset Analysis: Student Performance Factors
---------------------------------------------
The dataset used in this analysis, 'Student Performance Factors', 
is available at: https://www.kaggle.com/datasets/lainguyn123/student-performance-factors

It provides a comprehensive overview of various factors affecting 
student performance in exams. These include study habits, attendance, 
parental involvement, and other variables influencing academic success.
""")

time.sleep(10)

# -----------------------
# Load data
# -----------------------
students_data = pd.read_csv('students.csv')

print("---------------")
print(f"File information for 'students.csv':\n"
      f"  Rows   : {students_data.shape[0]}\n"
      f"  Columns: {students_data.shape[1]}")
print("---------------")

time.sleep(5)

print("\n\n Dataset Variables :\n\n" + "\n".join(students_data.columns))

time.sleep(10)

print("\n---------------")
print("\n Some columns contain string data:\n\n", students_data[students_data.columns[3:5]].head(3))


time.sleep(5)

# Map categorical to numeric
replace_map = {
    "High": 3, "Medium": 2, "Low": 1,
    "Yes": 1, "No": 0,
    "Public": 1, "Private": 0,
    "Positive": 1, "Negative": 0,
    "High School": 1, "College": 2, "Postgraduate": 3,
    "Near": 3, "Moderate": 2, "Far": 1,
    "Female": 1, "Male": 0,
    "Neutral": 2
}

# Replace object columns with numeric
for col in students_data.select_dtypes(include=['object']):
    students_data[col] = students_data[col].map(replace_map).fillna(0)

# Ensure all numeric
students_data = students_data.apply(pd.to_numeric)

# Save cleaned CSV
students_data.to_csv('students_cleaned.csv', index=False)

print("\n\n---------------")
print("\n Categorical string columns have been encoded as numerical values:\n\n", students_data[students_data.columns[3:5]].head(3))


time.sleep(5)


# Features and target for regression
X = students_data.drop(columns=['Exam_Score'])
y = students_data['Exam_Score']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -------------------------
# Model 1: Lasso Regression
# -------------------------
model1 = Lasso(alpha=0.4, max_iter=1000)
model1.fit(X_train, y_train)
pred1 = model1.predict(X_test)
rmse_1 = math.sqrt(mean_squared_error(y_test, pred1))
r2_1 = r2_score(y_test, pred1)

print("\n=== Model 1: Lasso Regression ===")
print("RMSE:", round(rmse_1, 2))
print("R²  :", round(r2_1, 2))

time.sleep(5)

plt.figure(figsize=(15, 4))
plt.plot(y_test.values, label="Actual", alpha=0.7, color='red')
plt.plot(pred1, label="Predicted", alpha=0.7, color='blue')
plt.title("Actual vs Predicted (Overlap) for Lasso Regression")
plt.xlabel("Sample Index")
plt.ylabel("Exam Score")
plt.legend()
plt.show()



# -------------------------------
# Model 2: Decision Tree Regressor
# -------------------------------
model2 = DecisionTreeRegressor(random_state=10)
model2.fit(X_train, y_train)
pred2 = model2.predict(X_test)
rmse_2 = math.sqrt(mean_squared_error(y_test, pred2))
r2_2 = r2_score(y_test, pred2)

print("\n=== Model 2: Decision Tree Regressor ===")
print("RMSE:", round(rmse_2, 2))
print("R²  :", round(r2_2, 2))

time.sleep(5)

plt.figure(figsize=(15, 4))
plt.plot(y_test.values, label="Actual", alpha=0.7, color='red')  
plt.plot(pred2, label="Predicted", alpha=0.7, color='blue')       
plt.title("Actual vs Predicted (Overlap) for Decision Tree")
plt.xlabel("Sample Index")
plt.ylabel("Exam Score")
plt.legend()
plt.show()


# -------------------------
# Model 3: Elastic Net Regression
# -------------------------
model3 = ElasticNet(alpha=0.1, l1_ratio=0.2, max_iter=1000)
model3.fit(X_train, y_train)
pred3 = model3.predict(X_test)
rmse_3 = math.sqrt(mean_squared_error(y_test, pred3))
r2_3 = r2_score(y_test, pred3)

print("\n=== Model 3: Elastic Net Regression ===")
print("RMSE:", round(rmse_3, 2))
print("R²  :", round(r2_3, 2))

time.sleep(5)

plt.figure(figsize=(15, 4))
plt.plot(y_test.values, label="Actual", alpha=0.7, color='red')
plt.plot(pred3, label="Predicted", alpha=0.7, color='blue')
plt.title("Actual vs Predicted (Overlap) for Elastic Net Regression")
plt.xlabel("Sample Index")
plt.ylabel("Exam Score")
plt.legend()
plt.show()


# -----------------------
# Create binary column based on mean of Exam_Score
# -----------------------

print("\n---------------")
mean_exam_score = students_data['Exam_Score'].mean()
print(f" Mean Exam Score: {mean_exam_score:.2f}")
print("---------------")

time.sleep(5)

students_data['Exam_Score_binary'] = np.where(students_data['Exam_Score'] < mean_exam_score, 0, 1)

print(students_data[students_data.columns[-2:]].head(3))


time.sleep(5)

# Features and target for classification
X_class = students_data.drop(columns=['Exam_Score', 'Exam_Score_binary'])
y_class = students_data['Exam_Score_binary']

X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_class, y_class, test_size=0.2, random_state=42)

# -----------------------
#  Classification Models with confusion matrix visualization
# -----------------------

# --- Model 4: Support Vector Machine ---
svm_model = SVC(kernel='linear', random_state=42)
svm_model.fit(X_train_c, y_train_c)
svm_pred = svm_model.predict(X_test_c)

correct_svm = sum(y == p for y, p in zip(y_test_c, svm_pred))
incorrect_svm = len(y_test_c) - correct_svm

print("\n=== Model 4: Support Vector Machine ===")
print(f"Correct: {correct_svm}")
print(f"Incorrect: {incorrect_svm}")
print(f"Accuracy: {100 * correct_svm / len(y_test_c):.2f}%")


time.sleep(5)

cm_svm = confusion_matrix(y_test_c, svm_pred)
disp_svm = ConfusionMatrixDisplay(confusion_matrix=cm_svm)
disp_svm.plot(cmap='Greens')
plt.title("SVM Confusion Matrix")
plt.show()

# --- Model 5: k-Nearest Neighbors ---

knn_model = KNeighborsClassifier(n_neighbors=3)
knn_model.fit(X_train_c, y_train_c)
knn_pred = knn_model.predict(X_test_c)

correct_knn = sum(y == p for y, p in zip(y_test_c, knn_pred))
incorrect_knn = len(y_test_c) - correct_knn

print("\n=== Model 5: k-Nearest Neighbors ===")
print(f"Correct: {correct_knn}")
print(f"Incorrect: {incorrect_knn}")
print(f"Accuracy: {100 * correct_knn / len(y_test_c):.2f}%")


time.sleep(5)


cm_knn = confusion_matrix(y_test_c, knn_pred)
disp_knn = ConfusionMatrixDisplay(confusion_matrix=cm_knn)
disp_knn.plot(cmap='Greens')
plt.title("KNN Confusion Matrix")
plt.show()

# --- Model 6: Logistic Regression ---

log_reg_model = LogisticRegression(max_iter=1000, random_state=42)
log_reg_model.fit(X_train_c, y_train_c)
log_reg_pred = log_reg_model.predict(X_test_c)

correct_log_reg = sum(y == p for y, p in zip(y_test_c, log_reg_pred))
incorrect_log_reg = len(y_test_c) - correct_log_reg

print("\n=== Model 6: Logistic Regression ===")
print(f"Correct: {correct_log_reg}")
print(f"Incorrect: {incorrect_log_reg}")
print(f"Accuracy: {100 * correct_log_reg / len(y_test_c):.2f}%")


time.sleep(5)

cm_log_reg = confusion_matrix(y_test_c, log_reg_pred)
disp_log_reg = ConfusionMatrixDisplay(confusion_matrix=cm_log_reg)
disp_log_reg.plot(cmap='Greens')
plt.title("Logistic Regression Confusion Matrix")
plt.show()




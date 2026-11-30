
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve
)

data = pd.read_csv("dataset_12000_records.csv")

print("Dataset shape:", data.shape)

print("Missing values:", data.isnull().sum().sum())

print("Duplicate rows:", data.duplicated().sum())

print("\nColumn names:")
print(data.columns.tolist())

print("\nData types:")
print(data.dtypes)

print("\nFirst 5 rows:")
print(data.head())

print("\nDescriptive statistics:")
print(data.describe())

target = "Readmitted_30_Days"

print("\nTarget distribution:")
print(data[target].value_counts())

print("\nTarget percentage:")
print(
    data[target].value_counts(normalize=True) * 100
)



data[target].value_counts().sort_index().plot(
    kind="bar",
    title="30-Day Readmission Distribution"
)

plt.xlabel("Readmitted within 30 Days")
plt.ylabel("Number of Patients")

plt.xticks(
    [0, 1],
    ["No Readmission", "Readmitted"]
)

plt.show()



print("\nMissing values by column:")

print(data.isnull().sum())


data = data.drop("Patient_ID", axis=1)


X = data.drop(target, axis=1)

y = data[target]


categorical_columns = [
    "Gender",
    "Smoking_Status",
    "Alcohol_Consumption",
    "Heart_Failure_Type"
]

numerical_columns = [
    column
    for column in X.columns
    if column not in categorical_columns
]


print("\nCategorical columns:")
print(categorical_columns)

print("\nNumerical columns:")
print(numerical_columns)


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining data:", X_train.shape)

print("Testing data:", X_test.shape)


numerical_processing = Pipeline([
    ("missing", SimpleImputer(strategy="median")),
    ("scaling", StandardScaler())
])


categorical_processing = Pipeline([
    ("missing", SimpleImputer(strategy="most_frequent")),
    ("encoding", OneHotEncoder(
        handle_unknown="ignore"
    ))
])



preprocessing = ColumnTransformer([
    ("numerical", numerical_processing, numerical_columns),
    ("categorical", categorical_processing, categorical_columns)
])


logistic = LogisticRegression(
    max_iter=2000,
    random_state=42
)

knn = KNeighborsClassifier()

tree = DecisionTreeClassifier(
    random_state=42
)



logistic_pipeline = Pipeline([
    ("preprocessing", preprocessing),
    ("model", logistic)
])


logistic_parameters = {
    "model__C": [0.01, 0.1, 1, 10]
}


logistic_search = GridSearchCV(
    logistic_pipeline,
    logistic_parameters,
    cv=5,
    scoring="roc_auc"
)


logistic_search.fit(X_train, y_train)


print("\n================ LOGISTIC REGRESSION ================")

print("Best C:", logistic_search.best_params_)

print(
    "Best CV ROC-AUC:",
    round(logistic_search.best_score_, 3)
)



knn_pipeline = Pipeline([
    ("preprocessing", preprocessing),
    ("model", knn)
])


knn_parameters = {
    "model__n_neighbors": [5, 15, 25, 51]
}


knn_search = GridSearchCV(
    knn_pipeline,
    knn_parameters,
    cv=5,
    scoring="roc_auc"
)


knn_search.fit(X_train, y_train)


print("\n================ KNN ================")

print(
    "Best k:",
    knn_search.best_params_
)

print(
    "Best CV ROC-AUC:",
    round(knn_search.best_score_, 3)
)



tree_pipeline = Pipeline([
    ("preprocessing", preprocessing),
    ("model", tree)
])


tree_parameters = {
    "model__max_depth": [3, 5, 8, 10],

    "model__min_samples_leaf": [
        1, 25, 50
    ]
}


tree_search = GridSearchCV(
    tree_pipeline,
    tree_parameters,
    cv=5,
    scoring="roc_auc"
)


tree_search.fit(X_train, y_train)


print("\n================ DECISION TREE ================")

print(
    "Best parameters:",
    tree_search.best_params_
)

print(
    "Best CV ROC-AUC:",
    round(tree_search.best_score_, 3)
)


models = {
    "Logistic Regression": logistic_search.best_estimator_,
    "KNN": knn_search.best_estimator_,
    "Decision Tree": tree_search.best_estimator_
}



def evaluate_model(model, X_data, y_data):

    prediction = model.predict(X_data)

    probability = model.predict_proba(X_data)[:, 1]

    accuracy = accuracy_score(
        y_data,
        prediction
    )

    precision = precision_score(
        y_data,
        prediction
    )

    recall = recall_score(
        y_data,
        prediction
    )

    f1 = f1_score(
        y_data,
        prediction
    )

    auc = roc_auc_score(
        y_data,
        probability
    )

    return accuracy, precision, recall, f1, auc



results = []


for name, model in models.items():

    train_results = evaluate_model(
        model,
        X_train,
        y_train
    )

    test_results = evaluate_model(
        model,
        X_test,
        y_test
    )

    train_accuracy = train_results[0]

    test_accuracy = test_results[0]

    train_auc = train_results[4]

    test_auc = test_results[4]


   
    if train_auc - test_auc > 0.08:

        diagnosis = "Overfitting"

    elif train_auc < 0.70 and test_auc < 0.70:

        diagnosis = "Underfitting"

    else:

        diagnosis = "Good generalization"


    results.append({

        "Model": name,

        "Train Accuracy": train_accuracy,

        "Test Accuracy": test_accuracy,

        "Precision": test_results[1],

        "Recall": test_results[2],

        "F1 Score": test_results[3],

        "ROC-AUC": test_results[4],

        "Train ROC-AUC": train_auc,

        "Fit Diagnosis": diagnosis

    })



results = pd.DataFrame(results)

results = results.set_index("Model")


print("\n================ FINAL MODEL COMPARISON ================")

print(
    results.round(3)
)




fig, axes = plt.subplots(
    1,
    3,
    figsize=(15, 4)
)


for axis, (name, model) in zip(
    axes,
    models.items()
):

    prediction = model.predict(X_test)

    cm = confusion_matrix(
        y_test,
        prediction
    )

    print("\n", name)
    print("Confusion Matrix:")
    print(cm)

    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[
            "No Readmission",
            "Readmitted"
        ]
    ).plot(
        ax=axis,
        colorbar=False
    )

    axis.set_title(name)


plt.tight_layout()

plt.show()



plt.figure(figsize=(8, 6))


for name, model in models.items():

    probability = model.predict_proba(
        X_test
    )[:, 1]

    fpr, tpr, _ = roc_curve(
        y_test,
        probability
    )

    auc = roc_auc_score(
        y_test,
        probability
    )

    plt.plot(
        fpr,
        tpr,
        label=f"{name} (AUC = {auc:.3f})"
    )



plt.plot(
    [0, 1],
    [0, 1],
    "k--"
)


plt.xlabel("False Positive Rate")

plt.ylabel("True Positive Rate")

plt.title("ROC Curves")

plt.legend()

plt.show()




results[
    [
        "Test Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC"
    ]
].plot(
    kind="bar",
    figsize=(10, 5)
)


plt.title("Test Performance Comparison")

plt.ylabel("Score")

plt.ylim(0, 1)

plt.xticks(rotation=0)

plt.show()



results[
    [
        "Train Accuracy",
        "Test Accuracy"
    ]
].plot(
    kind="bar",
    figsize=(8, 5)
)


plt.title("Training vs Testing Accuracy")

plt.ylabel("Accuracy")

plt.ylim(0, 1)

plt.xticks(rotation=0)

plt.show()



print("\n================ CLASS WEIGHT EXPERIMENT ================")


for name in [
    "Logistic Regression",
    "Decision Tree"
]:

    model = models[name]

   
    balanced_model = model.set_params(
        model__class_weight="balanced"
    )

    balanced_model.fit(
        X_train,
        y_train
    )

    prediction = balanced_model.predict(
        X_test
    )

    print("\n", name)

    print(
        "Precision:",
        round(
            precision_score(
                y_test,
                prediction
            ),
            3
        )
    )

    print(
        "Recall:",
        round(
            recall_score(
                y_test,
                prediction
            ),
            3
        )
    )

    print(
        "F1 Score:",
        round(
            f1_score(
                y_test,
                prediction
            ),
            3
        )
    )
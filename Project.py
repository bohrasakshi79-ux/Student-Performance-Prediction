import pandas as pd
import seaborn as sb
import matplotlib.pyplot as plt
import time as t
import sklearn.utils as u
import sklearn.preprocessing as pp
import sklearn.tree as tr
import sklearn.ensemble as es
import sklearn.metrics as m
import sklearn.linear_model as lm
import sklearn.neural_network as nn
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import GridSearchCV, StratifiedKFold
#import random as rnd
import warnings as w
w.filterwarnings('ignore')
data = pd.read_csv("AI-Data.csv")
# ---- NEW FEATURE: Correlation Heatmap ----
plt.figure(figsize=(12, 8))
sb.heatmap(data.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()
# -----------------------------------------
ch = 0
while(ch != 10):
    print("1.Marks Class Count Graph\t2.Marks Class Semester-wise Graph\n3.Marks Class Gender-wise Graph\t4.Marks Class Nationality-wise Graph\n5.Marks Class Grade-wise Graph\t6.Marks Class Section-wise Graph\n7.Marks Class Topic-wise Graph\t8.Marks Class Stage-wise Graph\n9.Marks Class Absent Days-wise\t10.No Graph\n")
    ch = int(input("Enter Choice: "))
    if (ch == 1):
        print("Loading Graph....\n")
        t.sleep(1)
        print("\tMarks Class Count Graph")
        axes = sb.countplot(x='Class', data=data, order=['L', 'M', 'H'])
        plt.show()
    elif (ch == 2):
        print("Loading Graph....\n")
        t.sleep(1)
        print("\tMarks Class Semester-wise Graph")
        fig, axesarr = plt.subplots(1, figsize=(10, 6))
        sb.countplot(x='Semester', hue='Class', data=data, hue_order=['L', 'M', 'H'], axes=axesarr)
        plt.show()
    elif (ch == 3):
        print("Loading Graph..\n")
        t.sleep(1)
        print("\tMarks Class Gender-wise Graph")
        fig, axesarr = plt.subplots(1, figsize=(10, 6))
        sb.countplot(x='gender', hue='Class', data=data, order=['M', 'F'], hue_order=['L', 'M', 'H'], axes=axesarr)
        plt.show()
    elif (ch == 4):
        print("Loading Graph..\n")
        t.sleep(1)
        print("\tMarks Class Nationality-wise Graph")
        fig, axesarr = plt.subplots(1, figsize=(10, 6))
        sb.countplot(x='NationalITy', hue='Class', data=data, hue_order=['L', 'M', 'H'], axes=axesarr)
        plt.show()
    elif (ch == 5):
        print("Loading Graph: \n")
        t.sleep(1)
        print("\tMarks Class Grade-wise Graph")
        fig, axesarr = plt.subplots(1, figsize=(10, 6))
        sb.countplot(x='GradeID', hue='Class', data=data, order=['G-02', 'G-04', 'G-05', 'G-06', 'G-07', 'G-08', 'G-09', 'G-10', 'G-11', 'G-12'], hue_order = ['L', 'M', 'H'], axes=axesarr)
        plt.show()
    elif (ch ==6):
        print("Loading Graph..\n")
        t.sleep(1)
        print("\tMarks Class Section-wise Graph")
        fig, axesarr = plt.subplots(1, figsize=(10, 6))
        sb.countplot(x='SectionID', hue='Class', data=data, hue_order = ['L', 'M', 'H'], axes=axesarr)
        plt.show()
    elif (ch == 7):
        print("Loading Graph..\n")
        t.sleep(1)
        print("\tMarks Class Topic-wise Graph")
        fig, axesarr = plt.subplots(1, figsize=(10, 6))
        sb.countplot(x='Topic', hue='Class', data=data, hue_order = ['L', 'M', 'H'], axes=axesarr)
        plt.show()
    elif (ch == 8):
        print("Loading Graph..\n")
        t.sleep(1)
        print("\tMarks Class Stage-wise Graph")
        fig, axesarr = plt.subplots(1, figsize=(10, 6))
        sb.countplot(x='StageID', hue='Class', data=data, hue_order = ['L', 'M', 'H'], axes=axesarr)
        plt.show()
    elif (ch == 9):
        print("Loading Graph..\n")
        t.sleep(1)
        print("\tMarks Class Absent Days-wise Graph")
        fig, axesarr = plt.subplots(1, figsize=(10, 6))
        sb.countplot(x='StudentAbsenceDays', hue='Class', data=data, hue_order = ['L', 'M', 'H'], axes=axesarr)
        plt.show()
if(ch == 10):
    print("Exiting..\n")
    t.sleep(1)
#cor = data.corr()
#print(cor)
data = data.drop("gender", axis=1)
data = data.drop("StageID", axis=1)
data = data.drop("GradeID", axis=1)
data = data.drop("NationalITy", axis=1)
data = data.drop("PlaceofBirth", axis=1)
data = data.drop("SectionID", axis=1)
data = data.drop("Topic", axis=1)
data = data.drop("Semester", axis=1)
data = data.drop("Relation", axis=1)
data = data.drop("ParentschoolSatisfaction", axis=1)
data = data.drop("ParentAnsweringSurvey", axis=1)
#data = data.drop("VisITedResources", axis=1)
data = data.drop("AnnouncementsView", axis=1)

countD = 0 
countP = 0
countL = 0
countR = 0
countN = 0
gradeID_dict = {"G-01" : 1,
                "G-02" : 2,
                "G-03" : 3,
                "G-04" : 4,
                "G-05" : 5,
                "G-06" : 6,
                "G-07" : 7,
                "G-08" : 8,
                "G-09" : 9,
                "G-10" : 10,
                "G-11" : 11,
                "G-12" : 12}
data = data.replace({"GradeID" : gradeID_dict})
#sig = []
# Explicit encoding of target and absence category

data["Class"] = data["Class"].map({
    "H": 0,
    "L": 1,
    "M": 2
})

data["StudentAbsenceDays"] = data["StudentAbsenceDays"].map({
    "Above-7": 0,
    "Under-7": 1
})

# Check encoding
print("\nChecking encoded values:")
print(data[["Class", "StudentAbsenceDays"]].head())

print("\nMissing values:")
print(data[["Class", "StudentAbsenceDays"]].isnull().sum())

# Stop if any values were not encoded
assert not data[["Class", "StudentAbsenceDays"]].isnull().any().any(), \
    "Encoding error: Some values were not mapped!"
feature_columns = [
    "raisedhands",
    "VisITedResources",
    "Discussion",
    "StudentAbsenceDays"
]

feats = data[feature_columns].to_numpy(dtype=float)
lbls = data["Class"].to_numpy(dtype=int)

feats_Train, feats_Test, lbls_Train, lbls_Test = train_test_split(
    feats,
    lbls,
    test_size=0.30,
    random_state=42,
    stratify=lbls
)

# ==========================================
# IMPROVED MODEL TRAINING USING GRIDSEARCHCV
# ==========================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# 1. DECISION TREE
print("\nTuning Decision Tree...")

modelD = GridSearchCV(
    tr.DecisionTreeClassifier(random_state=42),
    param_grid={
        "max_depth": [3, 5, 7, 10, None],
        "min_samples_leaf": [2, 5, 10],
        "criterion": ["gini", "entropy"]
    },
    scoring="f1_macro",
    cv=cv,
    n_jobs=-1
)

modelD.fit(feats_Train, lbls_Train)
lbls_predD = modelD.predict(feats_Test)

print("Best Decision Tree parameters:", modelD.best_params_)
print("Decision Tree CV Macro F1:", round(modelD.best_score_, 3))


# 2. RANDOM FOREST
print("\nTuning Random Forest...")

modelR = GridSearchCV(
    es.RandomForestClassifier(random_state=42),
    param_grid={
        "n_estimators": [100, 200, 300],
        "max_depth": [5, 10, None],
        "min_samples_leaf": [1, 2, 4]
    },
    scoring="f1_macro",
    cv=cv,
    n_jobs=-1
)

modelR.fit(feats_Train, lbls_Train)
lbls_predR = modelR.predict(feats_Test)

print("Best Random Forest parameters:", modelR.best_params_)
print("Random Forest CV Macro F1:", round(modelR.best_score_, 3))



# ==========================================
# 3. PERCEPTRON WITH POLYNOMIAL FEATURES
# ==========================================

print("\nTuning Perceptron with Polynomial Features...")

modelP = GridSearchCV(
    make_pipeline(
        PolynomialFeatures(include_bias=False),
        StandardScaler(),
        lm.Perceptron(random_state=42)
    ),

    param_grid={
        "polynomialfeatures__degree": [1, 2],

        "perceptron__max_iter": [1000, 2000, 3000],

        "perceptron__penalty": [
            None, "l1", "l2"
        ],

        "perceptron__alpha": [
            0.0001, 0.001, 0.01
        ],

        "perceptron__class_weight": [
            None, "balanced"
        ],

        "perceptron__eta0": [
            0.001, 0.01, 0.1
        ]
    },

    scoring="f1_macro",
    cv=cv,
    n_jobs=-1
)

modelP.fit(feats_Train, lbls_Train)

lbls_predP = modelP.predict(feats_Test)

print("\nBest Perceptron parameters:")
print(modelP.best_params_)

print(
    "Polynomial Perceptron CV Macro F1:",
    round(modelP.best_score_, 3)
)
# 4. LOGISTIC REGRESSION
print("\nTuning Logistic Regression...")

modelL = GridSearchCV(
    make_pipeline(
        StandardScaler(),
        lm.LogisticRegression(
            max_iter=3000,
            random_state=42
        )
    ),
    param_grid={
        "logisticregression__C": [0.001, 0.01, 0.1, 1, 10, 100],
        "logisticregression__class_weight": [None, "balanced"]
    },
    scoring="f1_macro",
    cv=cv,
    n_jobs=-1
)

modelL.fit(feats_Train, lbls_Train)
lbls_predL = modelL.predict(feats_Test)

print("Best Logistic Regression parameters:", modelL.best_params_)
print("Logistic Regression CV Macro F1:", round(modelL.best_score_, 3))



# ==========================================
# 5. IMPROVED NEURAL NETWORK (MLP)
# ==========================================

print("\nTuning Improved Neural Network...")

modelN = GridSearchCV(
    make_pipeline(
        StandardScaler(),
        nn.MLPClassifier(
            max_iter=3000,
            early_stopping=False,
            random_state=42
        )
    ),

    param_grid=[
        {
            "mlpclassifier__solver": ["lbfgs"],

            "mlpclassifier__hidden_layer_sizes": [
                (16,),
                (32,),
                (32, 16),
                (64, 32)
            ],

            "mlpclassifier__alpha": [
                0.0001,
                0.001,
                0.01
            ]
        },

        {
            "mlpclassifier__solver": ["adam"],

            "mlpclassifier__hidden_layer_sizes": [
                (16,),
                (32,),
                (32, 16),
                (64, 32)
            ],

            "mlpclassifier__alpha": [
                0.0001,
                0.001,
                0.01
            ],

            "mlpclassifier__learning_rate_init": [
                0.0005,
                0.001
            ]
        }
    ],

    scoring="f1_macro",
    cv=cv,
    n_jobs=-1
)

modelN.fit(feats_Train, lbls_Train)

lbls_predN = modelN.predict(feats_Test)

print("\nBest Neural Network parameters:")
print(modelN.best_params_)

print(
    "Improved Neural Network CV Macro F1:",
    round(modelN.best_score_, 3)
)


# ==========================================
# FINAL TEST ACCURACY
# ==========================================

accD = m.accuracy_score(lbls_Test, lbls_predD)
accR = m.accuracy_score(lbls_Test, lbls_predR)
accP = m.accuracy_score(lbls_Test, lbls_predP)
accL = m.accuracy_score(lbls_Test, lbls_predL)
accN = m.accuracy_score(lbls_Test, lbls_predN)

print("\nDECISION TREE")
print(m.classification_report(
    lbls_Test, lbls_predD, zero_division=0
))

print("\nRANDOM FOREST")
print(m.classification_report(
    lbls_Test, lbls_predR, zero_division=0
))

print("\nPERCEPTRON")
print(m.classification_report(
    lbls_Test, lbls_predP, zero_division=0
))

print("\nLOGISTIC REGRESSION")
print(m.classification_report(
    lbls_Test, lbls_predL, zero_division=0
))

print("\nNEURAL NETWORK")
print(m.classification_report(
    lbls_Test, lbls_predN, zero_division=0
))

print("\nAccuracy using Neural Network MLP Classifier: ", str(round(accN, 3)), "\n")
# Compare all five models using their test predictions.
model_predictions = {
    "Decision Tree": lbls_predD,
    "Random Forest": lbls_predR,
    "Perceptron": lbls_predP,
    "Logistic Regression": lbls_predL,
    "Neural Network": lbls_predN
}


results = []

model_objects = {
    "Decision Tree": modelD,
    "Random Forest": modelR,
    "Perceptron": modelP,
    "Logistic Regression": modelL,
    "Neural Network": modelN
}

for name, predictions in model_predictions.items():

    results.append({
        "Model": name,

        "Accuracy (%)": round(
            m.accuracy_score(
                lbls_Test, predictions
            ) * 100, 2
        ),

        "Weighted F1": round(
            m.f1_score(
                lbls_Test,
                predictions,
                average="weighted"
            ), 3
        ),

        "Macro F1": round(
            m.f1_score(
                lbls_Test,
                predictions,
                average="macro"
            ), 3
        ),

        "CV Macro F1": round(
            model_objects[name].best_score_, 3
        )
    })

comparison = pd.DataFrame(results)

print("\nIMPROVED MODEL COMPARISON")
print(comparison.to_string(index=False))

comparison.to_csv(
    "improved_model_comparison.csv",
    index=False
)




# Display all confusion matrices in one figure.
fig, axes = plt.subplots(2, 3, figsize=(15, 9))

for ax, (name, predictions) in zip(
    axes.flat, model_predictions.items()
):
    m.ConfusionMatrixDisplay.from_predictions(
        lbls_Test,
        predictions,
        labels=[0, 1, 2],
        display_labels=["High", "Low", "Medium"],
        cmap="Blues",
        colorbar=False,
        ax=ax
    )
    ax.set_title(name)

axes.flat[-1].axis("off")

plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=300)
plt.show()
choice = input("Do you want to test specific input (y or n): ")
if(choice.lower()=="y"):
    def get_count(prompt):
        while True:
            try:
                value = int(input(prompt))
                if value >= 0:
                    return value
                print("Enter zero or a positive whole number.")
            except ValueError:
                print("Enter a whole number, such as 70.")

    rai = get_count("Number of times hands raised: ")
    res = get_count("Number of learning-resource visits: ")
    dis = get_count("Number of discussion participations: ")

    while True:
        absence = input(
            "Absence category (Under-7 or Above-7): "
        ).strip().lower()

        if absence == "under-7":
            absc = 1
            break
        elif absence == "above-7":
            absc = 0
            break

        print("Please enter Under-7 or Above-7.")

    arr = np.array([rai, res, dis, absc])
    #arr = np.array([gen, rnd.randint(0, 30), rnd.randint(0, 30), sta, gra, rnd.randint(0, 30), rnd.randint(0, 30), sem, rel, rai, res, ann, dis, sur, sat, absc])
    predD = modelD.predict(arr.reshape(1, -1))
    predR = modelR.predict(arr.reshape(1, -1))
    predP = modelP.predict(arr.reshape(1, -1))
    predL = modelL.predict(arr.reshape(1, -1))
    predN = modelN.predict(arr.reshape(1, -1))
    performance_labels = {
        0: "High",
        1: "Low",
        2: "Medium"
    }

    predD = performance_labels[int(predD[0])]
    predR = performance_labels[int(predR[0])]
    predP = performance_labels[int(predP[0])]
    predL = performance_labels[int(predL[0])]
    predN = performance_labels[int(predN[0])]
    t.sleep(1)
    print("\nUsing Decision Tree Classifier: ", predD)
    t.sleep(1)
    print("Using Random Forest Classifier: ", predR)
    t.sleep(1)
    print("Using Linear Model Perceptron: ", predP)
    t.sleep(1)
    print("Using Linear Model Logisitic Regression: ", predL)
    t.sleep(1)
    print("Using Neural Network MLP Classifier: ", predN)
    print("\nExiting...")
    t.sleep(1)
else:
    print("Exiting..")
    t.sleep(1)
import numpy as np
import pandas as pd
from xgboost import XGBClassifier, plot_importance
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score,  RandomizedSearchCV, LeaveOneOut, cross_validate, GridSearchCV, StratifiedShuffleSplit
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix, roc_auc_score, matthews_corrcoef, make_scorer
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.svm import SVC, LinearSVC
import  umap
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

def nestedCV(pipe,param_dist,cv_inner, cv_outer,X,y,scorer="roc_auc"):
    '''
    Runs NestedCV to ensure that we are getting unbiased estimates of the performance of the models. 

    #----------
    #Inputs
    #-----------
    pipe - pipeline that will be run through GridSearchCV and cross validated
    param_grid - distribution of parameters that will be considered in the analysis
    cv_inner - the schema/folds that will be used for internal cross validation
    cv_outer - the schema/folds that will be used for exernal/outer cross validation
    X - the predictors
    y - the outcomes to train against.

    #----------
    # Outputs
    #----------
    scores - this outputs a dataframe with stored scores for Matthew's Correlation Coefficient, Balanced Accuracy Score and AUROC

    '''
    if scorer =="mcc":
        #update the scorer to be matthew's correlation coefficient
        scorer = make_scorer(matthews_corrcoef)
    elif scorer =="ba":
        scorer = make_scorer(balanced_accuracy_score)

    # Randomized search that will run INSIDE each outer fold
    search = RandomizedSearchCV(
        estimator=pipe,                 # your Pipeline
        n_iter=150,
        param_distributions=param_dist,
        scoring=scorer,    #outer scores computed separately below
        cv=cv_inner,                       # inner CV for tuning
        n_jobs=16,
        verbose=1,
        refit=True,
        random_state=42,
        error_score="raise"
    )

    #set up the scoring function outputes.
    scoring = {
        "ba": make_scorer(balanced_accuracy_score),
        "auc": "roc_auc",
        "mcc": make_scorer(matthews_corrcoef)
    }

    scores = cross_validate(search, X, y, cv=cv_outer, scoring=scoring, n_jobs=16)
 
    return scores 

#get the folds for nestedCV
inner = StratifiedShuffleSplit(random_state=1)
outer = StratifiedShuffleSplit(random_state=2)


#load in the "full metadata and see what I need to add"
fullMeta = pd.read_excel("/labs/mfischbe/bhislop/ML_models/EHR_only_AvC/MO_EHR_forML.xlsx")

#get the table ready... keeping only the needed variables. 
EHR = fullMeta.drop(["SampleID", "Operation date", "Ethnicity","Race","PMH","Med Pre (Pre-Op Note)","Med Post (Post-Op Clinic Note or Discharge Summary)"],axis=1)


outcomes = EHR[["Surgery Type","Grades"]]
predictors = EHR.drop(["Surgery Type","Grades"],axis=1)

smoking = predictors["Smoking"].to_list()

smoking = ["Former" if "former"==x or "Former "==x or "Former smoker"==x else x for x in smoking]
smoking = ["Smoker" if "Current"==x else x for x in smoking]
smoking = ["Never"  if "Non-smoker"==x or "Non-Smoker"==x else x for x in smoking]
predictors["Smoking"] = smoking

#predictors simplified to make it easy to understand.
predictors = predictors[["Age", "BMI", "Gender", "Smoking","HTN","HLD","DM2","CKD","CAD","AAA","pre-DM","AIAS","CVA","afib","disc","CHF","COPD","asthma","MR_TR","res_lg"]]


continuous_cols = ["Age", "BMI"]
categorical_cols = ["Smoking","Gender"]
binary_cols = ["HTN","HLD","DM2","CKD","CAD","AAA","pre-DM","AIAS","CVA","afib","disc","CHF","COPD","asthma","MR_TR","res_lg"]


preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), continuous_cols),         # scale continuous
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), categorical_cols),
        ("bin", "passthrough", binary_cols),                # leave as-is
    ]
)

outcomes["Surgery Type"].value_counts() #
y = outcomes["Surgery Type"]
#y = y.map({"Aneurysm": 1, "Control":0})


pipe = Pipeline([
    ("pre", preprocessor),
    ("model", LogisticRegression(penalty="elasticnet",solver="saga",class_weight="balanced",max_iter=1500,random_state=42)) #
])


param_dist = {
    "model__C": np.logspace(-3, 1, 10),        # inverse regularization strength (smaller = stronger)
    "model__l1_ratio": np.linspace(0, 1, 6)    # 0=L2, 1=L1, values in-between = elastic net
}

scoreUpdaters = ["roc_auc", "mcc", "ba"]
score_dict = {"roc_auc":[],"mcc":[],"ba":[]}
for scoreU in scoreUpdaters:
    #run nested CV print out the results for each of the scoring metrics
    scores = nestedCV(pipe,param_dist,inner,outer,predictors,y,scorer=scoreU)
    scores = pd.DataFrame(scores)
    score_dict[scoreU] = np.around(scores.mean(),decimals=2)

scores_LGR = pd.DataFrame(score_dict)
scores_LGR.to_csv("/labs/mfischbe/bhislop/ML_models/EHR_only_AvC/LGR_EHR_AvC.csv")


pipe = Pipeline([
    ('pre',preprocessor),
    ('model', XGBClassifier(
        eval_metric ='auc',
        tree_method="hist",
        random_state=42))
])

param_dist = {
    "model__n_estimators": np.linspace(5,20,6,dtype=int),
    "model__learning_rate": np.logspace(np.log10(0.005),np.log(0.2),8),
    "model__max_depth": [3, 4, 5, 6, 7, 8],
    "model__subsample": np.linspace(0.1,0.8,8)
}

scoreUpdaters = ["roc_auc", "mcc", "ba"]
score_dict = {"roc_auc":[],"mcc":[],"ba":[]}
for scoreU in scoreUpdaters:
    #run nested CV print out the results for each of the scoring metrics
    scores = nestedCV(pipe,param_dist,inner,outer,predictors,y,scorer=scoreU)
    scores = pd.DataFrame(scores)
    score_dict[scoreU] = np.around(scores.mean(),decimals=2)

scores_XGB = pd.DataFrame(score_dict)
scores_XGB.to_csv("/labs/mfischbe/bhislop/ML_models/EHR_only_AvC/XGB_EHR_AvC.csv")


pipe = Pipeline([
    ('pre', preprocessor),
    ('model', SVC(probability=True))
])

# ---- Search space (prefix with 'model__' since RF is under 'model' in the Pipeline)
param_dist = {
    'model__C': np.logspace(-3, 3, 20),
    'model__gamma': np.logspace(-4, 1, 20),
    'model__kernel': ['rbf', 'poly', 'sigmoid','linear']
}

scoreUpdaters = ["roc_auc", "mcc", "ba"]
score_dict = {"roc_auc":[],"mcc":[],"ba":[]}
for scoreU in scoreUpdaters:
    #run nested CV print out the results for each of the scoring metrics
    scores = nestedCV(pipe,param_dist,inner,outer,predictors,y,scorer=scoreU)
    scores = pd.DataFrame(scores)
    score_dict[scoreU] = np.around(scores.mean(),decimals=2)

scores_SVC = pd.DataFrame(score_dict)
scores_SVC.to_csv("/labs/mfischbe/bhislop/ML_models/EHR_only_AvC/SVC_EHR_AvC.csv")


param_dist = {
    'model__learning_rate': np.linspace(0.1, 10, 20),
    'model__n_estimators': np.linspace(2, 15, 14,dtype=int)
}
pipe = Pipeline([
    ('pre', preprocessor),
    ('model', AdaBoostClassifier(random_state=42))
])

scoreUpdaters = ["roc_auc", "mcc", "ba"]
score_dict = {"roc_auc":[],"mcc":[],"ba":[]}
for scoreU in scoreUpdaters:
    #run nested CV print out the results for each of the scoring metrics
    scores = nestedCV(pipe,param_dist,inner,outer,predictors,y,scorer=scoreU)
    scores = pd.DataFrame(scores)
    score_dict[scoreU] = np.around(scores.mean(),decimals=2)

scores_ADA = pd.DataFrame(score_dict)
scores_ADA.to_csv("/labs/mfischbe/bhislop/ML_models/EHR_only_AvC/ADA_EHR_AvC.csv")

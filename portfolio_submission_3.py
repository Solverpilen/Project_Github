
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import itertools
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn import metrics
from sklearn import svm
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_val_score
from sklearn import svm
from sklearn.model_selection import GridSearchCV 
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.decomposition import PCA
from sklearn.linear_model import SGDClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder
from imblearn.under_sampling import RandomUnderSampler
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_predict
import pickle


def clean(df):

    Q1 = df.quantile(0.25)
    Q3 = df.quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    df[(df >= lower_bound) & (df <= upper_bound)]

    df = df.dropna()
    df = df.drop_duplicates()

    return df


def confusion_matrix_plot(y_true, y_pred):

    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.show()

all_data = pd.read_csv('vegemite.csv')
all_data = clean(all_data)
all_data = all_data.sample(frac=1).reset_index(drop=True)
#remove_fraction = 0.80

# Sample rows to remsove
#rows_to_remove = all_data.sample(frac=remove_fraction, random_state=42)

# Drop them from the original DataFrame
#all_data = all_data.drop(rows_to_remove.index)
y_all_data = all_data["Class"]

rus = RandomUnderSampler(random_state=42)
all_data, y_all_data = rus.fit_resample(all_data, y_all_data)
print(all_data[all_data["Class"] == 0])
print(all_data[all_data["Class"] == 1])
print(all_data[all_data["Class"] == 2])



# Take a random sample
sample_df = all_data.sample(n=1000, random_state=42) 


 # or use frac=0.1 for 10% for example
all_data = all_data.drop(sample_df.index)

#<------------------------------------------------ACTIVITY 1----------------------------------------------------->

all_data = all_data.drop(['FFTE Feed tank level SP', 'TFE Steam temperature SP', 'TFE Product out temperature'], axis=1)
sample_df = sample_df.drop(['FFTE Feed tank level SP','TFE Steam temperature SP', 'TFE Product out temperature'], axis=1)
print(all_data["FFTE Pump 1"].unique())
print(all_data["FFTE Pump 2"].unique())

color_encoded_df = pd.DataFrame({'color': ['red', 'blue', 'green', 'red', 'green']})

le = LabelEncoder()
all_data["FFTE Pump 1"] = le.fit_transform(all_data['FFTE Pump 1'])
all_data["FFTE Pump 2"] = le.fit_transform(all_data['FFTE Pump 2'])
all_data["TFE Steam pressure SP"] = le.fit_transform(all_data['TFE Steam pressure SP'])
all_data["FFTE Pump 1 - 2"] = le.fit_transform(all_data['FFTE Pump 1 - 2'])
all_data["TFE Motor speed"] = le.fit_transform(all_data['TFE Motor speed'])


sample_df["FFTE Pump 1"] = le.fit_transform(sample_df['FFTE Pump 1'])
sample_df["FFTE Pump 2"] = le.fit_transform(sample_df['FFTE Pump 2'])
sample_df["TFE Steam pressure SP"] = le.fit_transform(sample_df['TFE Steam pressure SP'])
sample_df["FFTE Pump 1 - 2"] = le.fit_transform(sample_df['FFTE Pump 1 - 2'])
sample_df["TFE Motor speed"] = le.fit_transform(sample_df['TFE Motor speed'])


y_all_data = all_data["Class"]

all_data = all_data.drop(['Class'], axis=1)
X_train, X_test, y_train, y_test = train_test_split(all_data, y_all_data,
    test_size=0.3, random_state=1)
#<------------------------------------------------ACTIVITY 2----------------------------------------------------->

y_sample = sample_df["Class"]
X_sample = sample_df.drop(['Class'], axis=1)
selector = SelectKBest(score_func=f_classif, k=30)
X_train_sel = selector.fit_transform(X_train, y_train)
X_test_sel = selector.transform(X_test)
X_sample = selector.transform(X_sample)

X_sample = pd.DataFrame(X_sample, columns=selector.get_feature_names_out())

X_sample.to_csv('X_sample_df.csv', index=False)
y_sample.to_csv('y_sample_df.csv', index=False)


print(y_all_data.value_counts())
print(all_data.value_counts())


param_grid = {'C': [0.1, 1, 10],  
              'gamma': [1, 0.1, 0.01], 
              'kernel': ['rbf']}  


grid_train_test_1 = GridSearchCV(svm.SVC(), param_grid, verbose = 3, cv=10, n_jobs=-1) 

grid_train_test_1.fit(X_train_sel, y_train)

best_params = grid_train_test_1.best_params_
best_svc = svm.SVC(C=best_params['C'], kernel=best_params['kernel'], gamma=best_params['gamma'])

best_svc.fit(X_train_sel, y_train)
best_svc_y_pred = best_svc.predict(X_test_sel)
best_svc_accuracy = accuracy_score(y_test, best_svc_y_pred)
print(f"Accuracy score of train test split with selected 10 best: ", best_svc_accuracy)
scores = cross_val_score(best_svc, all_data, y_all_data, cv=10)
print("[SVM Cross-Val Accuracy]", scores.max())
print("classification report for SVM: ", classification_report(y_test, best_svc_y_pred))

print("confusion matrix for SVM: ", confusion_matrix(y_test, best_svc_y_pred))
y_pred_cv = cross_val_predict(best_svc, all_data, y_all_data, cv=10)
confusion_matrix_plot(y_all_data, y_pred_cv)
confusion_matrix_plot(y_test, best_svc_y_pred)





clf = DecisionTreeClassifier(random_state=42, max_depth=5)
clf.fit(X_train_sel, y_train)
y_pred = clf.predict(X_test_sel)
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy score of train test split with Decision Tree: ", accuracy)
scores = cross_val_score(clf, all_data, y_all_data, cv=10)
print("[DTC Cross-Val Accuracy]", scores.max())
print("classification report for DTC: ", classification_report(y_test, y_pred))

print("confusion matrix for DTC: ", confusion_matrix(y_test, y_pred))
y_pred_cv = cross_val_predict(clf, all_data, y_all_data, cv=10)
confusion_matrix_plot(y_all_data, y_pred_cv)
confusion_matrix_plot(y_test, y_pred)


sgd = SGDClassifier(max_iter=1000, tol=1e-3)
sgd.fit(X_train_sel, y_train)

# Predict and evaluate
y_pred = sgd.predict(X_test_sel)
print("Accuracy for sgd:", accuracy_score(y_test, y_pred))
scores = cross_val_score(sgd, all_data, y_all_data, cv=10)
print("[MLP Cross-Val Accuracy]", scores.max())
print("classification report for SGD: ", classification_report(y_test, y_pred))

print("confusion matrix for SGD: ", confusion_matrix(y_test, y_pred))
y_pred_cv = cross_val_predict(sgd, all_data, y_all_data, cv=10)
confusion_matrix_plot(y_all_data, y_pred_cv)
confusion_matrix_plot(y_test, y_pred)

rf = RandomForestClassifier(max_depth=2, random_state=0)
# Fit the model
rf.fit(X_train_sel, y_train)
y_pred = rf.predict(X_test_sel)

print("Accuracy for random forest tree:", accuracy_score(y_test, y_pred))
scores = cross_val_score(rf, all_data, y_all_data, cv=10)
print("[RFC Cross-Val Accuracy]", scores.max())
print("classification report for RFC: ", classification_report(y_test, y_pred))

print("confusion matrix for RFC: ", confusion_matrix(y_test, y_pred))
y_pred_cv = cross_val_predict(rf, all_data, y_all_data, cv=10)
confusion_matrix_plot(y_all_data, y_pred_cv)
confusion_matrix_plot(y_test, y_pred)

mlp = MLPClassifier(random_state=1, max_iter=300).fit(X_train_sel, y_train)

y_pred = mlp.predict(X_test_sel)
print("Accuracy for mlp classifier:", accuracy_score(y_test, y_pred))
scores = cross_val_score(mlp, all_data, y_all_data, cv=10)
y_pred_cv = cross_val_predict(mlp, all_data, y_all_data, cv=10)
print("[MLP Cross-Val Accuracy]", scores.max())
print("classification report for MLP: ", classification_report(y_test, y_pred))

print("confusion matrix for MLP: ", confusion_matrix(y_test, y_pred))
confusion_matrix_plot(y_all_data, y_pred_cv)
confusion_matrix_plot(y_test, y_pred)

with open('best_model.pkl', 'wb') as f:
    pickle.dump(best_svc, f)

with open('mlp_model.pkl', 'wb') as f:
    pickle.dump(mlp, f)

with open('rfc_model.pkl', 'wb') as f:
    pickle.dump(rf, f)

with open('sgd.pkl', 'wb') as f:
    pickle.dump(sgd, f)

with open('clf.pkl', 'wb') as f:
    pickle.dump(clf, f)




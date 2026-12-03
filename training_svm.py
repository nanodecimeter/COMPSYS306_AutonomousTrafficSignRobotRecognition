from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.svm import SVC
import numpy as np
from preprocessing import load_dataset, load_dataset_augmented
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import pickle

IMG_SIZE = (32, 24)  # keeps the 4:3 shape - use the SAME size in the robot's inference code
AUG_PROB = 0.5       # fraction of training images that also get a blurred copy

#Train on cs306 (stills + motion) plus blurred copies, test on test_dataset (no augmentation)
x_train, y_train, train_classes, groups = load_dataset_augmented("cs306", size=IMG_SIZE, aug_prob=AUG_PROB)
x_test,  y_test,  test_classes          = load_dataset("test_dataset", size=IMG_SIZE)
assert train_classes == test_classes, "train/test class folders don't match"
class_names = train_classes

print("Classes:", class_names)
print("Train per class (incl. blurred copies):", np.bincount(y_train, minlength=len(class_names)))
print("Test per class:                        ", np.bincount(y_test,  minlength=len(class_names)))

#The grid search for the svm model, change the parameters in param_grid
def run_svm_gridSearch():
    # Grouped folds: frames from the same recording session (and their blurred copies)
    # stay together, so the CV score isn't inflated by near-duplicates
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=1)

    param_grid = [
        {"kernel": ["linear"], "C": [0.1, 1, 10]},
        {"kernel": ["rbf"], "C": [0.1, 1, 10], "gamma": ["scale", "auto", 0.001, 0.01]},
        {"kernel": ["poly"], "C": [0.1, 1, 10], "gamma": ["scale", "auto"], "degree": [2, 3]}
    ]

    grid_search = GridSearchCV(
        estimator=SVC(random_state=1),
        param_grid=param_grid,
        cv=cv,
        scoring={"accuracy": "accuracy", "f1_macro": "f1_macro"},
        refit="f1_macro",
        n_jobs=6,
        verbose=2
    )

    grid_search.fit(x_train, y_train, groups=groups)
    print("Best param:", grid_search.best_params_)
    print("Best CV macro F1:", grid_search.best_score_)

#run_svm_gridSearch()


#Training the model with best parameters (Uncomment when needed)------
#Does the whole thing again but with the best parameters
final_model = SVC(
    kernel = "rbf",
    C=10,
    gamma = 'scale',
)
final_model.fit(x_train, y_train)

y_pred = final_model.predict(x_test)

#Checking the different metrics
print("Test accuracy:", accuracy_score(y_test, y_pred))
print("Test macro precision:", precision_score(y_test, y_pred, average="macro"))
print("Test macro recall:", recall_score(y_test, y_pred, average="macro"))
print("Test macro F1:", f1_score(y_test, y_pred, average="macro"))

#What it looks like for each class
print("\nPer-class report:")
print(classification_report(y_test, y_pred, labels=range(len(class_names)), target_names=class_names, zero_division=0))

#Pickle/save the model
with open("svm_model_aug.pkl", "wb") as f:
    pickle.dump(final_model, f)

print("\nModel Save Success!!!!!!!!")
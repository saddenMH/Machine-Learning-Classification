
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.naive_bayes import CategoricalNB
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import cross_val_score, train_test_split, StratifiedKFold
from sklearn.metrics import (accuracy_score, confusion_matrix, classification_report,
                             precision_score, recall_score, f1_score)
import warnings
warnings.filterwarnings('ignore')

os.makedirs("figures", exist_ok=True)

data = {
    'Outlook':     ['Sunny','Sunny','Overcast','Rain','Rain','Rain','Overcast',
                    'Sunny','Sunny','Rain','Sunny','Overcast','Overcast','Rain'],
    'Temperature': ['Hot','Hot','Hot','Mild','Cool','Cool','Cool','Mild',
                    'Cool','Mild','Mild','Mild','Hot','Mild'],
    'Humidity':    ['High','High','High','High','Normal','Normal','Normal','High',
                    'Normal','Normal','Normal','High','Normal','High'],
    'Wind':        ['Weak','Strong','Weak','Weak','Weak','Strong','Strong','Weak',
                    'Weak','Weak','Strong','Strong','Weak','Strong'],
    'PlayTennis':  ['No','No','Yes','Yes','Yes','No','Yes','No',
                    'Yes','Yes','Yes','Yes','Yes','No']
}
df = pd.DataFrame(data)
le = LabelEncoder()
X_pt = df[['Outlook','Temperature','Humidity','Wind']].apply(
    lambda col: le.fit_transform(col)
)
y_pt = le.fit_transform(df['PlayTennis'])
print("PART A: Decision Tree on PlayTennis")


dt = DecisionTreeClassifier(criterion='entropy', random_state=42)
cv = StratifiedKFold(n_splits=7, shuffle=True, random_state=42)
dt_cv_scores = cross_val_score(dt, X_pt, y_pt, cv=cv, scoring='accuracy')

print(f"7-Fold CV Accuracy scores: {np.round(dt_cv_scores, 3)}")
print(f"Mean Accuracy: {dt_cv_scores.mean():.4f} +/- {dt_cv_scores.std():.4f}")

dt.fit(X_pt, y_pt)
feature_names = ['Outlook', 'Temperature', 'Humidity', 'Wind']
class_names   = ['No', 'Yes']

fig, ax = plt.subplots(figsize=(14, 7))
plot_tree(dt, feature_names=feature_names, class_names=class_names,
          filled=True, rounded=True, fontsize=11, ax=ax)
plt.title("Decision Tree – PlayTennis Dataset", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('figures/dt_playttennis.png', dpi=150, bbox_inches='tight')
plt.close()
print("Decision tree visualisation saved to figures/dt_playttennis.png")

print("\nTree rules:")
print(export_text(dt, feature_names=feature_names))

y_pred_dt = dt.predict(X_pt)
print(f"\nTraining accuracy (full data): {accuracy_score(y_pt, y_pred_dt):.4f}")
cm_pt = confusion_matrix(y_pt, y_pred_dt)
fig, ax = plt.subplots(figsize=(5, 4))
im = ax.imshow(cm_pt, interpolation='nearest', cmap=plt.cm.Blues)
plt.colorbar(im, ax=ax)
tick_marks = np.arange(2)
ax.set_xticks(tick_marks)
ax.set_xticklabels(['No', 'Yes'], fontsize=12)
ax.set_yticks(tick_marks)
ax.set_yticklabels(['No', 'Yes'], fontsize=12)
thresh_pt = cm_pt.max() / 2.
for i in range(cm_pt.shape[0]):
    for j in range(cm_pt.shape[1]):
        ax.text(j, i, format(cm_pt[i, j], 'd'),
                ha='center', va='center',
                color='white' if cm_pt[i, j] > thresh_pt else 'black',
                fontsize=14)
ax.set_ylabel('True label', fontsize=12)
ax.set_xlabel('Predicted label', fontsize=12)
ax.set_title('DT Confusion Matrix – PlayTennis', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('figures/cm_playttennis.png', dpi=150, bbox_inches='tight')
plt.close()
print("PlayTennis confusion matrix saved to figures/cm_playttennis.png")


print("PART B: Naive Bayes vs Decision Tree on PlayTennis")

nb = CategoricalNB()
nb_cv_scores = cross_val_score(nb, X_pt, y_pt, cv=cv, scoring='accuracy')

print(f"DT  7-Fold CV: Mean={dt_cv_scores.mean():.4f}, Std={dt_cv_scores.std():.4f}")
print(f"NB  7-Fold CV: Mean={nb_cv_scores.mean():.4f}, Std={nb_cv_scores.std():.4f}")

fig, ax = plt.subplots(figsize=(8, 5))
x = np.arange(7)
width = 0.35
ax.bar(x - width/2, dt_cv_scores, width, label='Decision Tree',
       color='steelblue', alpha=0.85)
ax.bar(x + width/2, nb_cv_scores, width, label='Naive Bayes',
       color='darkorange', alpha=0.85)
ax.axhline(y=dt_cv_scores.mean(), color='steelblue', linestyle='--', linewidth=1.2,
           label=f'DT Mean={dt_cv_scores.mean():.2f}')
ax.axhline(y=nb_cv_scores.mean(), color='darkorange', linestyle='--', linewidth=1.2,
           label=f'NB Mean={nb_cv_scores.mean():.2f}')
ax.set_xlabel('Fold', fontsize=12)
ax.set_ylabel('Accuracy', fontsize=12)
ax.set_title('7-Fold CV Accuracy: Decision Tree vs Naive Bayes\n(PlayTennis Dataset)',
             fontsize=12, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels([f'Fold {i+1}' for i in range(7)])
ax.legend(fontsize=10)
ax.set_ylim(0, 1.15)
plt.tight_layout()
plt.savefig('figures/comparison_playttennis.png', dpi=150, bbox_inches='tight')
plt.close()
print("Comparison chart saved to figures/comparison_playttennis.png")


print("PART C: Decision Tree on UCI Car Evaluation Dataset")

cols = ['buying', 'maint', 'doors', 'persons', 'lug_boot', 'safety', 'class']
car_df = pd.read_csv('car.data', header=None, names=cols)
print(f"Dataset shape: {car_df.shape}")
print(f"\nClass distribution:\n{car_df['class'].value_counts()}")

le2 = LabelEncoder()
car_encoded = car_df.copy()
for col in cols:
    car_encoded[col] = le2.fit_transform(car_df[col])

X_car = car_encoded[cols[:-1]].values
y_car = car_encoded['class'].values
print(f"\nClass labels: {sorted(car_df['class'].unique())}")

X_train, X_test, y_train, y_test = train_test_split(
    X_car, y_car, test_size=0.2, random_state=42, stratify=y_car
)
print(f"\nTrain size: {len(X_train)}, Test size: {len(X_test)}")

dt_car = DecisionTreeClassifier(criterion='entropy', max_depth=8, random_state=42)
dt_car.fit(X_train, y_train)
y_pred_car = dt_car.predict(X_test)

acc  = accuracy_score(y_test, y_pred_car)
prec = precision_score(y_test, y_pred_car, average='weighted', zero_division=0)
rec  = recall_score(y_test, y_pred_car, average='weighted', zero_division=0)
f1   = f1_score(y_test, y_pred_car, average='weighted', zero_division=0)
cm   = confusion_matrix(y_test, y_pred_car)

print(f"\nAccuracy:  {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall:    {rec:.4f}")
print(f"F1-Score:  {f1:.4f}")

le_class = LabelEncoder().fit(car_df['class'])
print("\nClassification Report:")
print(classification_report(y_test, y_pred_car,
                             target_names=le_class.classes_, zero_division=0))

print("\nConfusion Matrix:")
print(cm)

fig, ax = plt.subplots(figsize=(7, 5.5))
im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.colorbar(im, ax=ax)
tick_marks = np.arange(len(le_class.classes_))
ax.set_xticks(tick_marks)
ax.set_xticklabels(le_class.classes_, rotation=30, ha='right', fontsize=11)
ax.set_yticks(tick_marks)
ax.set_yticklabels(le_class.classes_, fontsize=11)
thresh = cm.max() / 2.
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        ax.text(j, i, format(cm[i, j], 'd'),
                ha='center', va='center',
                color='white' if cm[i, j] > thresh else 'black', fontsize=12)
ax.set_ylabel('Actual Label', fontsize=12)
ax.set_xlabel('Predicted Label', fontsize=12)
ax.set_title('Confusion Matrix – Car Evaluation Dataset\n(Decision Tree, max_depth=8)',
             fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig('figures/cm_car.png', dpi=150, bbox_inches='tight')
plt.close()
print("\nConfusion matrix saved to figures/cm_car.png")
print("\nPer-class metrics:")
for i, cls in enumerate(le_class.classes_):
    tp = cm[i, i]
    fn = cm[i, :].sum() - tp
    fp = cm[:, i].sum() - tp
    p  = tp / (tp + fp) if (tp + fp) > 0 else 0
    r  = tp / (tp + fn) if (tp + fn) > 0 else 0
    f  = 2 * p * r / (p + r) if (p + r) > 0 else 0
    print(f"  {cls:6s}: Precision={p:.3f}, Recall={r:.3f}, "
          f"F1={f:.3f}, Support={cm[i,:].sum()}")

print("  figures/dt_playttennis.png       (Part A - tree visualisation)")
print("  figures/cm_playttennis.png       (Part A - DT confusion matrix)")
print("  figures/comparison_playttennis.png (Part B - CV bar chart)")
print("  figures/cm_car.png               (Part C - Car dataset CM)")

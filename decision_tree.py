#-------------------------------------------------------------------------
# AUTHOR: Kevin Nevarez
# FILENAME: decision_tree.py
# SPECIFICATION: Decision Tree implementation
# FOR: CS 4210- Assignment #1
# TIME SPENT: 1 hour
#-----------------------------------------------------------*/

#IMPORTANT NOTE: DO NOT USE ANY ADVANCED PYTHON LIBRARY TO COMPLETE THIS CODE SUCH AS numpy OR pandas. You have to work here only with standard
# dictionaries, lists, and arrays

#importing some Python libraries
from sklearn import tree
import matplotlib.pyplot as plt
import csv
db = []
X = []
Y = []

#reading the data in a csv file
with open('contact_lens.csv', 'r') as csvfile:
  reader = csv.reader(csvfile)
  for i, row in enumerate(reader):
      if i > 0: #skipping the header
         db.append (row)

#encode the original categorical training features into numbers and add to the 4D array X.

age_dict = {'Young': 0, 'Presbyopic': 1, 'Prepresbyopic': 2}
prescription_dict = {'Myope': 0, 'Hypermetrope': 1}
astigmatism_dict = {'No': 0, 'Yes': 1}
tear_rate_dict = {'Reduced': 0, 'Normal': 1}

for row in db:
  row_in_x = [age_dict[row[0]], prescription_dict[row[1]], astigmatism_dict[row[2]], tear_rate_dict[row[3]]]
  X.append(row_in_x)

#encode the original categorical training classes into numbers and add to the vector Y.

recommendation_dict = {'No': 0, 'Yes': 1}

for row in db:
  row_in_y = recommendation_dict[row[4]]
  Y.append(row_in_y)

#fitting the decision tree to the data using entropy as your impurity measure

clf = tree.DecisionTreeClassifier(criterion='entropy')
clf = clf.fit(X, Y)

#plotting the decision tree
tree.plot_tree(clf, feature_names=['Age', 'Spectacle', 'Astigmatism', 'Tear'], class_names=['Yes','No'], filled=True, rounded=True)
plt.show()
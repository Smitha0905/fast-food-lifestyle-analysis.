from tkinter import messagebox
from tkinter import*
from tkinter import simpledialog
import tkinter
from tkinter import ttk
from tkinter import filedialog
import pandas as pd
global filename
model_folder = "model"
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix
import seaborn as sns
import os
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import os
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.linear_model import SGDClassifier
import io
from sklearn.linear_model import RidgeClassifier
from sklearn.ensemble import GradientBoostingClassifier
import joblib
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, StackingClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,classification_report
from PIL import Image, ImageTk
from sklearn.linear_model import PassiveAggressiveClassifier

filename = ""
X = None
Y = None
x_train = x_test = y_train = y_test = None
model_names = []

model_folder = "model"
metrics_overall = []
class_metrics_storage = {}
accuracy = []
precision = []
recall = []
fscore = []
categories=['average','excellent','poor']
target_name  ='Species'
# ================= DATASET UPLOAD =================
def uploadDataset(): 
    global df
    text.delete('1.0', END)

    filename = filedialog.askopenfilename(initialdir = "Dataset")
    df = pd.read_csv(filename)
    text.insert(END,str(df.head())+"\n\n")


def Preprocess_Dataset():
    global df, gender_le, digestive_le, health_le
    text.delete('1.0', END)

    le = LabelEncoder()

    for i in df.columns:
        if df[i].dtype == 'object':
            df[i] = le.fit_transform(df[i])

    text.insert(END,str(df.head())+"\n\n")

def perform_EDA():
    text.delete('1.0', END)

    # COUNT PLOT
    age_counts = df['Age'].value_counts().sort_index()

    plt.figure(figsize=(8,5))
    plt.bar(age_counts.index, age_counts.values)
    plt.xlabel("Age")
    plt.ylabel("Count")
    plt.title("Age Distribution")
    plt.xticks(rotation=45)
    plt.show()

    # HEATMAP
    corr = df.select_dtypes(include='number').corr()

    plt.figure(figsize=(8,6))
    plt.imshow(corr, interpolation='nearest')
    plt.colorbar()

    plt.xticks(range(len(corr.columns)), corr.columns, rotation=90)
    plt.yticks(range(len(corr.columns)), corr.columns)

    for i in range(len(corr.columns)):
        for j in range(len(corr.columns)):
            plt.text(j, i, f"{corr.iloc[i, j]:.2f}",
                     ha="center", va="center")

    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.show()

    
    
    
def Train_Test_Splitting():
    text.delete('1.0', END)
    global X,y
    global X_train,y_train,X_test,y_test
    X = df.drop("Overall_Health_Score", axis=1)
    y= df["Overall_Health_Score"]
    # Create a count plot
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# Display information about the dataset
    text.delete('1.0', END)
    text.insert(END, "Total records found in dataset: " + str(X.shape[0]) + "\n\n")
    text.insert(END, "Total records found in dataset to train: " + str(X_train.shape[0]) + "\n\n")
    text.insert(END, "Total records found in dataset to test: " + str(X_test.shape[0]) + "\n\n")

def Calculate_Metrics(algorithm, predict, y_test):
    global categories
    global model_names

    
    a = accuracy_score(y_test,predict)*100
    p = precision_score(y_test, predict,average='macro') * 100
    r = recall_score(y_test, predict,average='macro') * 100
    f = f1_score(y_test, predict,average='macro') * 100
    model_names.append(algorithm) 
    accuracy.append(a)
    precision.append(p)
    recall.append(r)
    fscore.append(f)
    
    text.insert(END,algorithm+" Accuracy  :  "+str(a)+"\n")
    text.insert(END,algorithm+" Precision : "+str(p)+"\n")
    text.insert(END,algorithm+" Recall    : "+str(r)+"\n")
    text.insert(END,algorithm+" FScore    : "+str(f)+"\n")
    conf_matrix = confusion_matrix(y_test, predict)
    total = sum(sum(conf_matrix))
    se = conf_matrix[0,0]/(conf_matrix[0,0]+conf_matrix[0,1])
    se = se* 100
    text.insert(END,algorithm+' Sensitivity : '+str(se)+"\n")
    sp = conf_matrix[1,1]/(conf_matrix[1,0]+conf_matrix[1,1])
    sp = sp* 100
    text.insert(END,algorithm+' Specificity : '+str(sp)+"\n\n")
    
    CR = classification_report(y_test, predict,target_names=categories)
    text.insert(END,algorithm+' Classification Report \n')
    text.insert(END,algorithm+ str(CR) +"\n\n")

    
    plt.figure(figsize =(6, 6)) 
    ax = sns.heatmap(conf_matrix, xticklabels = categories, yticklabels = categories, annot = True, cmap="viridis" ,fmt ="g");
    ax.set_ylim([0,len(categories)])
    plt.title(algorithm+" Confusion matrix") 
    plt.ylabel('True class') 
    plt.xlabel('Predicted class') 
    plt.show()       

def existing_classifier():
    
    global x_train,y_train,x_test,y_test
    text.delete('1.0', END)

    model = 'model/ridge_classifier.pkl'
    
    if os.path.exists(model):
        ridge_classifier = joblib.load(model)
        predict = ridge_classifier.predict(X_test)
       # Calculate_Metrics("RidgeClassifier", predict, y_test)
    
    else:
        ridge_classifier = RidgeClassifier(
        alpha=1.0,          # regularization strength (can tune)
        fit_intercept=True,
         random_state=42
        )
        
    ridge_classifier.fit(X_train, y_train)
    predict = ridge_classifier.predict(X_test)
        
    joblib.dump(ridge_classifier, model)
    print("Ridge Classifier trained and model weights saved.")
        
    Calculate_Metrics("RidgeClassifier", predict, y_test)

def passive_aggressive_classifier():
    
    global x_train,y_train,x_test,y_test
    text.delete('1.0', END)
    model = 'model/passive_aggressive_classifier.pkl'

    if os.path.exists(model): 
        passive_aggressive = joblib.load(model)
        predict = passive_aggressive.predict(X_test)
        Calculate_Metrics("Passive Aggressive Classifier", predict, y_test)

    else:
         passive_aggressive = PassiveAggressiveClassifier(C=1.0,max_iter=1000,tol=1e-3,random_state=42)
         passive_aggressive.fit(X_train, y_train)
         predict = passive_aggressive.predict(X_test)
         joblib.dump(passive_aggressive, model)
         print("Passive Aggressive Classifier trained and model weights saved.")
         Calculate_Metrics("Passive Aggressive Classifier", predict, y_test)

def Gradient_Boosting_Classifier():
    
    global x_train,y_train,x_test,y_test
    text.delete('1.0', END)
    model='model/gradient_boosting_classifier.pkl'
    if os.path.exists(model):
        
        gradient_boosting = joblib.load(model)
        predict = gradient_boosting.predict(X_test)
        Calculate_Metrics("GradientBoostingClassifier", predict, y_test)

    else:
        
        gradient_boosting =GradientBoostingClassifier(
            n_estimators=100,     # number of boosting stages
            learning_rate=0.1,    # contribution of each tree
            max_depth=3,          # depth of individual trees
            random_state=42
        )
    
        gradient_boosting.fit(X_train, y_train)
        predict = gradient_boosting.predict(X_test)
    
        joblib.dump(gradient_boosting, model)
        print("Gradient Boosting Classifier trained and model weights saved.")
    
        Calculate_Metrics("GradientBoostingClassifier", predict, y_test)

def stack_classifier():
    
    global x_train,y_train,x_test,y_test
    text.delete('1.0', END)
    model = 'model/stack_classifier.pkl'

    if os.path.exists(model):
        # Load the trained stacking classifier
        stacking_classifier = joblib.load(model)
        predict = stacking_classifier.predict(X_test)
        Calculate_Metrics("Stacking Classifier (SGD + ET + RF + GB)", predict, y_test)
    
    else:
        # Define base learners
        
        estimators = [
            ('sgd', SGDClassifier(loss='log_loss', max_iter=1000, random_state=42)),
            ('extra_trees', ExtraTreesClassifier(n_estimators=100, random_state=42)),
            ('random_forest', RandomForestClassifier(n_estimators=100, random_state=42)),
            ('gb', GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42))
        ]
    
        # Define stacking classifier with a meta-model
        stacking_classifier = StackingClassifier(estimators=estimators,final_estimator=GradientBoostingClassifier(n_estimators=50, learning_rate=0.05, max_depth=2, random_state=42),cv=5)
    
        # Train the stacking classifier
        stacking_classifier.fit(X_train, y_train)
        predict = stacking_classifier.predict(X_test)
    
        # Save the trained model
        joblib.dump(stacking_classifier, model)
        print("Stacking Classifier trained and model weights saved.")
    
        Calculate_Metrics("Stacking Classifier (SGD + ET + RF + GB)", predict, y_test)
        
def model_comparison_plot():

    if len(model_names) == 0:
        messagebox.showwarning("Warning", "Train models first!")
        return

    x = np.arange(len(model_names))
    width = 0.2

    plt.figure(figsize=(10,6))

    plt.bar(x - width*1.5, accuracy, width, label='Accuracy')
    plt.bar(x - width/2, precision, width, label='Precision')
    plt.bar(x + width/2, recall, width, label='Recall')
    plt.bar(x + width*1.5, fscore, width, label='F1-Score')

    plt.xticks(x, model_names, rotation=30)
    plt.ylabel("Score (%)")
    plt.title("Model Performance Comparison")
    plt.legend()
    plt.tight_layout()
    plt.show()


def predict_new_data():
    global filename, df

    # Select test dataset
    filename = filedialog.askopenfilename(
        title="Select Test Dataset",initialdir = "Dataset",
        filetypes=[("CSV files", "*.csv")]
    )

    if filename == "":
        return

    testdata_original = pd.read_csv(filename)
    testdata = pd.read_csv(filename)

    text.delete('1.0', END)
    text.insert(END, "Loaded Test Dataset:\n")

    # ---------------- PREPROCESS TEST DATA ----------------
    for col in testdata.columns:
        if testdata[col].dtype == 'object':
            le = LabelEncoder()
            testdata[col] = le.fit_transform(testdata[col])

    # ---------------- LOAD MODEL ----------------
    model_path = "model/stack_classifier.pkl"  

    if not os.path.exists(model_path):
        messagebox.showerror(
            "Error",
            "Model not found! Train model first."
        )
        return

    model = joblib.load(model_path)

    # ---------------- PREDICTION ----------------
    predictions = model.predict(testdata)

    # ---------------- SAVE OUTPUT ----------------
    output = testdata_original.copy()
    output["Output_Predicted_Health"] = [categories[i] for i in predictions]


    messagebox.showinfo("Success", "Prediction completed successfully!")

    text.insert(END, f'Predicted Outcomes for each row:\n')
    for index, row in output.iterrows():       
        text.insert(END, f'Row {index + 1}: {row.to_dict()}\n\n\n\n\n')


        
def exit_application():
    if messagebox.askokcancel("Exit", "Do you really want to exit?"):
        main.destroy()
from tkinter import *
from PIL import Image, ImageTk

main = Tk()
main.title("Impact of Fast Food System")

# Screen size
screen_width = main.winfo_screenwidth()
screen_height = main.winfo_screenheight()
main.geometry(f"{screen_width}x{screen_height}")

# ================= BACKGROUND =================
bg_image = Image.open("background.jpg")
bg_image = bg_image.resize((screen_width, screen_height), Image.LANCZOS)
bg_photo = ImageTk.PhotoImage(bg_image)

bg_label = Label(main, image=bg_photo)
bg_label.place(relx=0, rely=0, relwidth=1, relheight=1)

# ================= TITLE =================
title_font = ('times', 15, 'bold')
title = Label(
    main,
    text='Lifestyle Impact Assessment of Fast-Food Consumption Patterns using Health Outcome Prediction',
    bg='lightgreen',
    fg='black',
    font=title_font,
    height=2
)
title.place(relx=0.5, rely=0.02, anchor='n', relwidth=0.9)

# ================= BUTTON SETTINGS =================
btn_font = ('times', 12, 'bold')
BTN_W = 0.12
BTN_H = 0.05
START_X = 0.10
GAP_X = 0.16
ROW1_Y = 0.15
ROW2_Y = 0.25

# Common style
def styled_button(text, cmd, bg_color):
    return Button(
        main,
        text=text,
        command=cmd,
        bg=bg_color,
        fg="black",
        activebackground="darkblue",
        activeforeground="white",
        font=btn_font
    )

# ================= ROW 1 =================
styled_button("Uploading Dataset", uploadDataset, "lightpink")\
    .place(relx=START_X + GAP_X*0, rely=ROW1_Y, relwidth=BTN_W, relheight=BTN_H)

styled_button("Data Preprocessing", Preprocess_Dataset, "lightpink")\
    .place(relx=START_X + GAP_X*1, rely=ROW1_Y, relwidth=BTN_W, relheight=BTN_H)

styled_button("Data Analysis", perform_EDA, "lightpink")\
    .place(relx=START_X + GAP_X*2, rely=ROW1_Y, relwidth=BTN_W, relheight=BTN_H)

styled_button("Data Splitting", Train_Test_Splitting, "lightpink")\
    .place(relx=START_X + GAP_X*3, rely=ROW1_Y, relwidth=BTN_W, relheight=BTN_H)

styled_button("Train Ridge Model", existing_classifier, "lightpink")\
    .place(relx=START_X + GAP_X*4, rely=ROW1_Y, relwidth=BTN_W, relheight=BTN_H)

# ================= ROW 2 =================
styled_button("Train PAC Model", passive_aggressive_classifier, "lightpink")\
    .place(relx=START_X + GAP_X*0, rely=ROW2_Y, relwidth=BTN_W, relheight=BTN_H)

styled_button("Train GBC Model", Gradient_Boosting_Classifier, "lightpink")\
    .place(relx=START_X + GAP_X*1, rely=ROW2_Y, relwidth=BTN_W, relheight=BTN_H)

styled_button("Train Stack Model", stack_classifier, "lightpink")\
    .place(relx=START_X + GAP_X*2, rely=ROW2_Y, relwidth=BTN_W, relheight=BTN_H)

styled_button("Model Comparison", model_comparison_plot, "lightpink")\
    .place(relx=START_X + GAP_X*3, rely=ROW2_Y, relwidth=BTN_W, relheight=BTN_H)

styled_button("Predictions", predict_new_data, "lightgreen")\
    .place(relx=START_X + GAP_X*4, rely=ROW2_Y, relwidth=BTN_W, relheight=BTN_H)

# ================= EXIT BUTTON =================
styled_button("Exit", exit_application, "red")\
    .place(relx=0.90, rely=0.38, relwidth=0.08, relheight=BTN_H)

# ================= TEXT AREA =================
text_font = ('times', 12, 'bold')

text = Text(main, font=text_font)
scroll = Scrollbar(main, command=text.yview)
text.configure(yscrollcommand=scroll.set)

text.place(relx=0.22, rely=0.45, relwidth=0.45, relheight=0.45)

main.config(bg='DarkSlateGray1')
main.mainloop()

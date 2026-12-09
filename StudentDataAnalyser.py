#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt
import seaborn as sns
df=pd.read_csv('StudentPerformanceFactors (1).csv')
df
#prima data citim datele din csv ul furnizat si verificam citirea corecta


# In[2]:


df.isnull().sum()
#verificam daca exista goluri


# In[3]:


df['Teacher_Quality']=df['Teacher_Quality'].fillna(df['Teacher_Quality'].mode()[0])
df['Parental_Education_Level']=df['Parental_Education_Level'].fillna(df['Parental_Education_Level'].mode()[0])
df['Distance_from_Home']=df['Distance_from_Home'].fillna(df['Distance_from_Home'].mode()[0])
df.isnull().sum()
#eliminam golurile existente prin fill


# In[4]:


df['Learning_Disabilities_bin']=np.where(df['Learning_Disabilities']=='Yes',0,1)
df['Gender_bin']=np.where(df['Gender']=='Male',0,1)
df['Internet_Access_bin']=np.where(df['Internet_Access']=='No',0,1)
df['Extracurricular_Activities_bin']=np.where(df['Extracurricular_Activities']=='No',0,1)
df['School_Type_bin']=np.where(df['School_Type']=='Public',0,1)
#convertim datele care au doar doua optiuni in forma binara


# In[5]:


conditionsHome=[
    (df['Distance_from_Home']=='Near'),
    (df['Distance_from_Home']=='Moderate'),
    (df['Distance_from_Home']=='Far')
]
conditionsParents=[
    (df['Parental_Education_Level']=='College'),
    (df['Parental_Education_Level']=='High School'),
    (df['Parental_Education_Level']=='Postgraduate')
]
conditionsTeacher=[
    (df['Teacher_Quality']=='High'),
    (df['Teacher_Quality']=='Medium'),
    (df['Teacher_Quality']=='Low')
]
conditionsInvolvementParents=[
    (df['Parental_Involvement']=='High'),
    (df['Parental_Involvement']=='Medium'),
    (df['Parental_Involvement']=='Low')
]
conditionsAccess=[
    (df['Access_to_Resources']=='High'),
    (df['Access_to_Resources']=='Medium'),
    (df['Access_to_Resources']=='Low')
]
conditionsMotivation=[
    (df['Motivation_Level']=='High'),
    (df['Motivation_Level']=='Medium'),
    (df['Motivation_Level']=='Low')
]
conditionsIncome=[
    (df['Family_Income']=='High'),
    (df['Family_Income']=='Medium'),
    (df['Family_Income']=='Low')
]
conditionsPeer=[
    (df['Peer_Influence']=='Positive'),
    (df['Peer_Influence']=='Neutral'),
    (df['Peer_Influence']=='Negative')
]
choices=[2,1,0]
choicesPeer=[-1,0,1]
df['Distance_From_Home_num']=np.select(conditionsHome,choices,default=-1)
df['Parental_Education_Level_num']=np.select(conditionsParents,choices,default=-1)
df['Teacher_Quality_num']=np.select(conditionsTeacher,choices,default=-1)
df['Parental_Involvement_num']=np.select(conditionsInvolvementParents,choices,default=-1)
df['Access_to_Resources_num']=np.select(conditionsAccess,choices,default=-1)
df['Motivation_Level_num']=np.select(conditionsMotivation,choices,default=-1)
df['Family_Income_num']=np.select(conditionsIncome,choices,default=-1)
df['Peer_Influence_num']=np.select(conditionsPeer,choicesPeer,default=-2)
df.head()
#inocuim celelalte date in forma numerica si verificam corectitudinea convertiri


# In[6]:


df.drop(['Learning_Disabilities','Gender','Internet_Access','Extracurricular_Activities','School_Type','Distance_from_Home','Parental_Education_Level','Teacher_Quality','Parental_Involvement','Access_to_Resources','Motivation_Level','Family_Income','Peer_Influence'],axis=1,inplace=True)
#eliminam coloanele cu date netransformate astfel incat sa avem doar valori numerice scalabile


# In[7]:


df.head(30)
#am verificat sa fie totul in regula 


# In[8]:


df.to_csv('StudentPerformanceFactors_Cleaned.csv',index=False)
df=pd.read_csv('StudentPerformanceFactors_Cleaned.csv')
df.head()
#mutam acum datele intr-un csv curat


# In[9]:


df.describe()
#verificam intervalele si tendinte din vederea per ansamblu a datelor


# In[10]:


df.info()


# In[11]:


df.isna().sum()
#verificam sa nu existe goluri


# In[12]:


df.groupby('Exam_Score').mean()
#grupam pe baza scorului din examen pentru a gasi o tendinta sau un punct critic care sa modifice acest rezultat la examen


# In[13]:


df.groupby('Hours_Studied').mean()
#Din toate datele orele studiate au sarit la ochi ca un bun factor care influenteza nota obtinutta


# In[14]:


df.groupby('Attendance').mean()
#Si prezenta pare a fi un factor foarte relevant 


# In[15]:


sns.regplot(x='Attendance', y='Exam_Score', data=df,
            scatter_kws={'alpha':0.3},
            line_kws={'color':'black'})
plt.title('The corelation betwen hours of study and exam grade')
plt.show()
#grafic reprezentativ pentru corelatia dintre orele de studiu si nota la examen


# In[16]:


studentsPassing=list(df[df['Exam_Score']>=75]['Hours_Studied'].dropna())
studentsFailing=list(df[df['Exam_Score']<75]['Hours_Studied'].dropna())
xmin=min(min(studentsPassing),min(studentsFailing)) 
xmax=max(max(studentsPassing),max(studentsFailing)) 
width=(xmax - xmin)/40
sns.histplot(studentsPassing, color='red', kde=True,
             bins=np.arange(xmin, xmax, width),
             stat='density', alpha=0.5, label='Exam_Score ≥ 75')

sns.histplot(studentsFailing, color='green', kde=True,
             bins=np.arange(xmin, xmax, width),
             stat='density', alpha=0.5, label='Exam_Score < 75')

plt.legend()
plt.xlabel('Hours Studied')
plt.ylabel('Density')
plt.title('Performance distribution based on the hours studied')
plt.show()
#distributia notelor in functie de orele de studiu care ne arata ca odata cu cresterea excesiva a orelor de studiu tinde sa scada nota finala


# In[17]:


sns.lmplot(x='Hours_Studied', y='Exam_Score', data=df[df['Exam_Score']>=50], height=5, aspect=1.5)
plt.title('Hours Studied vs Exam Score')
plt.xlabel('Hours Studied')
plt.ylabel('Exam Score')
plt.show()
#Cel mai bun grafic pentru a ilustra cresterea liniara a notelor de examen corelate la timp


# In[18]:


from sklearn.model_selection import train_test_split
features=df.drop('Exam_Score',axis=1)
labels=df['Exam_Score']
#Aici separam intrarile de  data pe care dorim sa o prezicem in cazul asta nota de examen astfel features devin datele de intrare iar labels adica examen score modelele de iesire


# In[19]:


x_train,x_test,y_train,y_test=train_test_split(features,labels,test_size=0.4,random_state=42)
#aici alocam cate date oferim modelului de train in cazul acesta 60% din toate datele


# In[20]:


x_test,x_val,y_test,y_val=train_test_split(x_test,y_test,test_size=0.5,random_state=42)
#aici alocam cate date oferim pentru test si val care se v or imparti 50/50 adica aproximativ 20% din toate intrarile


# In[21]:


x_train
#incepem train ul concret furnizand datele


# In[22]:


x_val


# In[23]:


x_test


# In[24]:


y_train


# In[25]:


y_val


# In[26]:


y_test


# In[27]:


round(x_train.shape[0]/df.shape[0],2)
#verificam daca am alocat procentajul propus 


# In[28]:


round(x_val.shape[0]/df.shape[0],2)


# In[29]:


round(x_test.shape[0]/df.shape[0],2)


# In[30]:


round(y_train.shape[0]/df.shape[0],2)


# In[31]:


round(y_val.shape[0]/df.shape[0],2)


# In[32]:


round(y_test.shape[0]/df.shape[0],2)


# In[33]:


x_train.to_csv('train_features.csv', index=False)
x_val.to_csv('val_features.csv', index=False)
x_test.to_csv('test_features.csv', index=False)

y_train.to_csv('train_labels.csv', index=False)
y_val.to_csv('val_labels.csv', index=False)
y_test.to_csv('test_labels.csv', index=False)
#alocam csv uri cu datele necesare si impartitre pentru antrenarea modelului ML


# In[34]:


from sklearn.ensemble import RandomForestClassifier    
from sklearn.model_selection import cross_val_score
#importam modelul ML random forest classifier deoarece este cel mai potrivit pentru asemenea aproximari cu variatii asa mari si cu mult noise in date


# In[35]:


train_features = pd.read_csv('train_features.csv')
train_labels = pd.read_csv('train_labels.csv')
#oferim denumiri csv urilor alocate anterior


# In[36]:


rf_model = RandomForestClassifier()

rf_model_scores = cross_val_score(rf_model, train_features, train_labels.values.ravel(), cv=5)
#oferim datele modelului


# In[37]:


rf_model_scores
#obtinem acuratetea modelului care desi pare foarte mica cca 20% este perfect normala datorita naturi valorilor care variaza in intervalul 49-101 si a noise ului din foisierul de intrare


# In[38]:


from sklearn.model_selection import GridSearchCV   


# In[39]:


rf_model = RandomForestClassifier()

h_params = {
    'n_estimators': [5, 25, 50, 75],
    'max_depth': [2, 5, 10, 20, None]
}

cv_rf_model = GridSearchCV(rf_model, h_params, cv=5)
cv_rf_model.fit(train_features, train_labels.values.ravel())
#importam un modul de cautare exhaustiva bazata pe parametri multiploi


# In[40]:


cv_rf_model.best_params_
#arata configuratia optima a modelului random forest


# In[41]:


cv_rf_model.cv_results_
#obtinem rezultatele in ansamblu


# In[42]:


for mean, std, params in zip(cv_rf_model.cv_results_['mean_test_score'], cv_rf_model.cv_results_['std_test_score'], cv_rf_model.cv_results_['params']):
    print(round(mean, 3), '(+/-)', round(std, 3), params)
    #Obtinem estimari de acuratete in funvctie de parametri


# In[43]:


from sklearn.metrics import accuracy_score, precision_score, recall_score
#importam mecanisme de evaluare ML


# In[44]:


train_features = pd.read_csv('train_features.csv')
train_labels = pd.read_csv('train_labels.csv')

val_features = pd.read_csv('val_features.csv')
val_labels = pd.read_csv('val_labels.csv')

test_features = pd.read_csv('test_features.csv')
test_labels = pd.read_csv('test_labels.csv')
#Alocam datele de intrare din csv


# In[45]:


rf_model_1 = RandomForestClassifier(n_estimators=75, max_depth=10)
rf_model_1.fit(train_features, train_labels.values.ravel())

rf_model_2 = RandomForestClassifier(n_estimators=75, max_depth=20)
rf_model_2.fit(train_features, train_labels.values.ravel())

rf_model_3 = RandomForestClassifier(n_estimators=75, max_depth=None)
rf_model_3.fit(train_features, train_labels.values.ravel())
#folosim numarul de estimatori si adancimea  are au oferit cele mai bune rezultate


# In[46]:


y_predict_rf1 = rf_model_1.predict(val_features)
y_predict_rf1
#testam prezicerile de la primul rf


# In[47]:


y_predict_rf2 = rf_model_2.predict(val_features)
y_predict_rf2
#prezicerile dupa al doilea rf


# In[48]:


y_predict_rf3 = rf_model_3.predict(val_features)
y_predict_rf3
#prezicerile dupa al treil;ea rf


# In[49]:


accuracy_rf1 = round(accuracy_score(val_labels, y_predict_rf1), 3)
accuracy_rf1
#testam acuratetea rf-ului


# In[50]:


precision_rf1 = round(precision_score(val_labels, y_predict_rf1, average='macro'), 3)
precision_rf1
#testam precizia rf ului


# In[51]:


recall_rf1 = round(recall_score(val_labels, y_predict_rf1,average='macro'), 3)
recall_rf1
#rechemam rf-ul


# In[53]:


y_predict = rf_model_3.predict(features)
accuracy_rf = round(accuracy_score(labels, y_predict), 3)
precision_rf = round(precision_score(labels, y_predict, average='weighted'), 3)
recall_rf = round(recall_score(labels, y_predict, average='weighted'), 3)
print(f'Model --> \n\n max depth: {rf_model_3.max_depth}, \n nr_est: {rf_model_3.n_estimators}, \n \n '\
      f'Acc: {accuracy_rf} \n Prec: {precision_rf} \n Rec: {recall_rf}')
#cream functia apelabila de predictie y_predict si facem un test


# In[54]:


features
#verificam features sa nun contina exam scores


# In[58]:


labels
#verificam labels sa aiba doar notele examenului


# In[59]:


y_predict
#verificam functia


# In[60]:


df['Model Prediction'] = y_predict
#adaugam o coloana cu predictile modelului


# In[61]:


df
#afoisam ca sa verificam sa fie totul ok sa avem coloana cu predictile


# In[62]:


df_all=pd.read_csv('StudentPerformanceFactors (1).csv')


# In[63]:


df_all['Model Prediction']=y_predict


# In[64]:


df_all[df_all['Exam_Score']!=df_all['Model Prediction']]
#verificam din toate valorile cate sunt prezise de modelul ML rezultat bun raportat la natura datelor


# In[65]:


df_all.columns
#cautam toate coloanele


# In[66]:


n = 100  
np.random.seed(42)
new_students_list = {
    'Hours_Studied': np.random.randint(0, 40, n),
    'Attendance': np.random.randint(40, 100, n),
    'Parental_Involvement': np.random.choice(['Low', 'Medium', 'High'], n),
    'Access_to_Resources': np.random.choice(['Low', 'Medium', 'High'], n),
    'Extracurricular_Activities': np.random.choice(['Yes', 'No'], n),
    'Sleep_Hours': np.random.randint(4, 9, n),
    'Previous_Scores': np.random.randint(30, 100, n),
    'Motivation_Level': np.random.choice(['Low', 'Medium', 'High'], n),
    'Internet_Access': np.random.choice(['Yes', 'No'], n),
    'Family_Income': np.random.choice(['Low', 'Medium', 'High'], n),
    'Tutoring_Sessions': np.random.randint(0, 5, n),
    'Teacher_Quality': np.random.choice(['Low', 'Medium', 'High'], n),
    'School_Type': np.random.choice(['Public', 'Private'], n),
    'Peer_Influence': np.random.choice(['Negative', 'Neutral', 'Positive'], n),
    'Physical_Activity': np.random.randint(0, 5, n),
    'Learning_Disabilities': np.random.choice(['Yes', 'No'], n),
    'Parental_Education_Level': np.random.choice(
        ['High School', 'Undergraduate', 'Postgraduate'], n),
    'Distance_from_Home': np.random.choice(['Near', 'Moderate', 'Far'], n),
    'Gender': np.random.choice(['Male', 'Female'], n),
    'Exam_Score':np.random.randint(50,100,n)
}
df_new = pd.DataFrame(new_students_list)
print("--- Date noi încărcate ---")
print(df_new.head())
#generam 100 de date simmulate aleatoiru fara o logica anume


# In[67]:


df_new['Learning_Disabilities_bin'] = np.where(df_new['Learning_Disabilities'] == 'Yes', 0, 1)
df_new['Gender_bin'] = np.where(df_new['Gender'] == 'Male', 0, 1)
df_new['Internet_Access_bin'] = np.where(df_new['Internet_Access'] == 'No', 0, 1)
df_new['Extracurricular_Activities_bin'] = np.where(df_new['Extracurricular_Activities'] == 'No', 0, 1)
df_new['School_Type_bin'] = np.where(df_new['School_Type'] == 'Public', 0, 1)
conditionsHome = [
    (df_new['Distance_from_Home'] == 'Near'),
    (df_new['Distance_from_Home'] == 'Moderate'),
    (df_new['Distance_from_Home'] == 'Far')
]
conditionsParents = [
    (df_new['Parental_Education_Level'] == 'College'),
    (df_new['Parental_Education_Level'] == 'High School'),
    (df_new['Parental_Education_Level'] == 'Postgraduate')
]
conditionsTeacher = [
    (df_new['Teacher_Quality'] == 'High'),
    (df_new['Teacher_Quality'] == 'Medium'),
    (df_new['Teacher_Quality'] == 'Low')
]
conditionsInvolvementParents = [
    (df_new['Parental_Involvement'] == 'High'),
    (df_new['Parental_Involvement'] == 'Medium'),
    (df_new['Parental_Involvement'] == 'Low')
]
conditionsAccess = [
    (df_new['Access_to_Resources'] == 'High'),
    (df_new['Access_to_Resources'] == 'Medium'),
    (df_new['Access_to_Resources'] == 'Low')
]
conditionsMotivation = [
    (df_new['Motivation_Level'] == 'High'),
    (df_new['Motivation_Level'] == 'Medium'),
    (df_new['Motivation_Level'] == 'Low')
]
conditionsIncome = [
    (df_new['Family_Income'] == 'High'),
    (df_new['Family_Income'] == 'Medium'),
    (df_new['Family_Income'] == 'Low')
]
conditionsPeer = [
    (df_new['Peer_Influence'] == 'Positive'),
    (df_new['Peer_Influence'] == 'Neutral'),
    (df_new['Peer_Influence'] == 'Negative')
]
choices = [2, 1, 0]
choicesPeer = [-1, 0, 1]
df_new['Distance_From_Home_num'] = np.select(conditionsHome, choices, default=-1)
df_new['Parental_Education_Level_num'] = np.select(conditionsParents, choices, default=-1)
df_new['Teacher_Quality_num'] = np.select(conditionsTeacher, choices, default=-1)
df_new['Parental_Involvement_num'] = np.select(conditionsInvolvementParents, choices, default=-1)
df_new['Access_to_Resources_num'] = np.select(conditionsAccess, choices, default=-1)
df_new['Motivation_Level_num'] = np.select(conditionsMotivation, choices, default=-1)
df_new['Family_Income_num'] = np.select(conditionsIncome, choices, default=-1)
df_new['Peer_Influence_num'] = np.select(conditionsPeer, choicesPeer, default=-2)
df_new.head()
#curatam datele generate si le afisam 


# In[68]:


df_new.drop(['Learning_Disabilities','Gender','Internet_Access','Extracurricular_Activities','School_Type','Distance_from_Home','Parental_Education_Level','Teacher_Quality','Parental_Involvement','Access_to_Resources','Motivation_Level','Family_Income','Peer_Influence'],axis=1,inplace=True)


# In[69]:


df_new.head()
#xcuratam coloanele


# In[70]:


features_new=df_new.drop('Exam_Score',axis=1)
labels_new=df_new['Exam_Score']
#scoatem exam score din features si ilm adaugam in labels


# In[71]:


y_predict_new = rf_model_3.predict(features_new)

accuracy_rf_new = round(accuracy_score(labels_new, y_predict_new), 3)
precision_rf_new = round(precision_score(labels_new, y_predict_new, average='macro'), 3)
recall_rf_new = round(recall_score(labels_new, y_predict_new, average='macro'), 3)

print(
    f"Model -->\n\n"
    f"max depth: {rf_model_3.max_depth}\n"
    f"nr_estimators: {rf_model_3.n_estimators}\n\n"
    f"Acc: {accuracy_rf_new}\n"
    f"Prec: {precision_rf_new}\n"
    f"Rec: {recall_rf_new}"
)
#definim functia pentru noul set de date si afisam acuratete precizie, un rezultat slab datorita bnaturi random al datelor


# In[72]:


df_new['Scores_Prediction']=y_predict_new
df_new
#afisam


# In[ ]:


new_student = {
    'Hours_Studied': int(input("Hours Studied: ")),
    'Attendance': int(input("Attendance (%): ")),
    'Sleep_Hours': int(input("Sleep Hours: ")),
    'Previous_Scores': int(input("Previous Scores: ")),
    'Tutoring_Sessions': int(input("Tutoring Sessions: ")),
    'Physical_Activity': int(input("Physical Activity (0-5): ")),
    'Parental_Involvement': input("Parental Involvement (Low/Medium/High): "),
    'Access_to_Resources': input("Access to Resources (Low/Medium/High): "),
    'Motivation_Level': input("Motivation Level (Low/Medium/High): "),
    'Internet_Access': input("Internet Access (Yes/No): "),
    'Family_Income': input("Family Income (Low/Medium/High): "),
    'Teacher_Quality': input("Teacher Quality (Low/Medium/High): "),
    'School_Type': input("School Type (Public/Private): "),
    'Peer_Influence': input("Peer Influence (Negative/Neutral/Positive): "),
    'Learning_Disabilities': input("Learning Disabilities (Yes/No): "),
    'Parental_Education_Level': input("Parental Education Level (High School/College/Postgraduate): "),
    'Distance_from_Home': input("Distance from Home (Near/Moderate/Far): "),
    'Gender': input("Gender (Male/Female): ")
}
student_df = pd.DataFrame([new_student])
student_df['Learning_Disabilities_bin'] = np.where(student_df['Learning_Disabilities'] == 'Yes', 0, 1)
student_df['Gender_bin'] = np.where(student_df['Gender'] == 'Male', 0, 1)
student_df['Internet_Access_bin'] = np.where(student_df['Internet_Access'] == 'No', 0, 1)
student_df['Extracurricular_Activities_bin'] = np.where(student_df.get('Extracurricular_Activities', 'No') == 'No', 0, 1)
student_df['School_Type_bin'] = np.where(student_df['School_Type'] == 'Public', 0, 1)
conditionsHome = [
    (student_df['Distance_from_Home'] == 'Near'),
    (student_df['Distance_from_Home'] == 'Moderate'),
    (student_df['Distance_from_Home'] == 'Far')
]
conditionsParents = [
    (student_df['Parental_Education_Level'] == 'College'),
    (student_df['Parental_Education_Level'] == 'High School'),
    (student_df['Parental_Education_Level'] == 'Postgraduate')
]
conditionsTeacher = [
    (student_df['Teacher_Quality'] == 'High'),
    (student_df['Teacher_Quality'] == 'Medium'),
    (student_df['Teacher_Quality'] == 'Low')
]
conditionsInvolvementParents = [
    (student_df['Parental_Involvement'] == 'High'),
    (student_df['Parental_Involvement'] == 'Medium'),
    (student_df['Parental_Involvement'] == 'Low')
]
conditionsAccess = [
    (student_df['Access_to_Resources'] == 'High'),
    (student_df['Access_to_Resources'] == 'Medium'),
    (student_df['Access_to_Resources'] == 'Low')
]
conditionsMotivation = [
    (student_df['Motivation_Level'] == 'High'),
    (student_df['Motivation_Level'] == 'Medium'),
    (student_df['Motivation_Level'] == 'Low')
]
conditionsIncome = [
    (student_df['Family_Income'] == 'High'),
    (student_df['Family_Income'] == 'Medium'),
    (student_df['Family_Income'] == 'Low')
]
conditionsPeer = [
    (student_df['Peer_Influence'] == 'Positive'),
    (student_df['Peer_Influence'] == 'Neutral'),
    (student_df['Peer_Influence'] == 'Negative')
]
choices = [2, 1, 0]
choicesPeer = [-1, 0, 1]
student_df['Distance_From_Home_num'] = np.select(conditionsHome, choices, default=-1)
student_df['Parental_Education_Level_num'] = np.select(conditionsParents, choices, default=-1)
student_df['Teacher_Quality_num'] = np.select(conditionsTeacher, choices, default=-1)
student_df['Parental_Involvement_num'] = np.select(conditionsInvolvementParents, choices, default=-1)
student_df['Access_to_Resources_num'] = np.select(conditionsAccess, choices, default=-1)
student_df['Motivation_Level_num'] = np.select(conditionsMotivation, choices, default=-1)
student_df['Family_Income_num'] = np.select(conditionsIncome, choices, default=-1)
student_df['Peer_Influence_num'] = np.select(conditionsPeer, choicesPeer, default=-2)
features = student_df[['Hours_Studied', 'Attendance', 'Sleep_Hours', 'Previous_Scores',
                       'Tutoring_Sessions', 'Physical_Activity',
                       'Learning_Disabilities_bin', 'Gender_bin', 'Internet_Access_bin',
                       'Extracurricular_Activities_bin', 'School_Type_bin',
                       'Distance_From_Home_num', 'Parental_Education_Level_num',
                       'Teacher_Quality_num', 'Parental_Involvement_num', 'Access_to_Resources_num',
                       'Motivation_Level_num', 'Family_Income_num', 'Peer_Influence_num']]
predicted_score = rf_model_3.predict(features)[0]
print(f"\nPredicted Exam Score: {predicted_score:.1f}")
#am creat o functie care permite utilizatorului sa isi introduca propriul student spre testare


# In[79]:


def suggest_improvements(student_df, model, feature_cols):
    suggestions = []
    df_test = student_df.copy()
    base_prediction = model.predict(df_test[feature_cols])[0]
    df_test['Hours_Studied'] += 5
    pred_hours = model.predict(df_test[feature_cols])[0]
    if pred_hours > base_prediction:
        suggestions.append(
            f"Increasing study hours by 5 may increase the predicted score from {base_prediction} to {pred_hours}"
        )
    df_test['Hours_Studied'] -= 5
    df_test['Motivation_Level_num'] = np.clip(
        df_test['Motivation_Level_num'] + 1, 0, 2
    )
    pred_motivation = model.predict(df_test[feature_cols])[0]
    if pred_motivation > base_prediction:
        suggestions.append(
            f"Increasing motivation level may increase the predicted score from {base_prediction} to {pred_motivation}"
        )
    df_test['Motivation_Level_num'] -= 1
    df_test['Tutoring_Sessions'] += 1
    pred_tutoring = model.predict(df_test[feature_cols])[0]
    if pred_tutoring > base_prediction:
        suggestions.append(
            f"Adding one tutoring session may increase the predicted score from {base_prediction} to {pred_tutoring}"
        )
    df_test['Tutoring_Sessions'] -= 1
    df_test['Sleep_Hours'] = np.clip(df_test['Sleep_Hours'] + 1, 4, 10)
    pred_sleep = model.predict(df_test[feature_cols])[0]
    if pred_sleep > base_prediction:
        suggestions.append(
            f"Increasing sleep duration by 1 hour may increase the predicted score from {base_prediction} to {pred_sleep}"
        )

    return suggestions


# In[80]:


feature_cols = rf_model_3.feature_names_in_.tolist()

student_suggestions = suggest_improvements(
    student_df,
    rf_model_3,
    feature_cols
)

for s in student_suggestions:
    print("-", s)
    #aici se genereaza sugestii pentru cresterea notei studentului daca exista


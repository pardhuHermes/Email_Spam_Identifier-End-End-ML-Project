import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import os
import json
import pickle

def load_data():
    """Loading Data..."""
    df = pd.read_csv(r'interim_data\df_lemma.csv')
    return df

def vecotorize_text(df_text):
    """Convert Words to number (Vectorization)"""
    ## Fill np.nan values as Nothing. 
    df_text = df_text.fillna("").astype(str) 
    ## Vectorization
    tfidf = TfidfVectorizer(smooth_idf=True,norm='l2',max_features=50)
    matrix = tfidf.fit_transform(df_text)
    return matrix

def train_test(df,matrix):
    y = df['target']
    X = matrix.toarray()
    X_train, X_test, y_train , y_test = train_test_split(X,y,test_size=0.20,random_state=27)
    return X_train,X_test,y_train,y_test

def model_build_prediction(x_train,x_test,y_train,y_test):
    ## Random forest model fitting
    rfc = RandomForestClassifier(n_estimators=50,random_state=27)
    rfc.fit(x_train,y_train)
    ## prediction
    y_pred_rfc = rfc.predict(x_test)
    return classification_report(y_test,y_pred_rfc,output_dict=True),rfc

def save_report(report,model):
    data_path = os.path.join('reports')
    os.makedirs(data_path,exist_ok=True)
    report_df = pd.DataFrame(report).transpose()
    report_df.to_csv(r'reports\rf_metric.csv')

    ## Save model in models dir using pkl
    data_path = os.path.join('models')
    os.makedirs(data_path,exist_ok=True)
    filepath = r'models\rf_model.pkl'
    with open(filepath, "wb") as f:
        pickle.dump(model, f)


df = load_data()
tfidf_matrix = vecotorize_text(df['text'])
X_train,X_test,y_train,y_test = train_test(df,tfidf_matrix)
model_report,model = model_build_prediction(X_train,X_test,y_train,y_test)
save_report(model_report,model)

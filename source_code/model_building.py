import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import os
import json
import pickle
import yaml


def load_params(params_path):
    """load parameter from yaml file"""
    try:
        with open(params_path,'r') as file:
            params = yaml.safe_load(file)
        return params
    except Exception as e:
        print('load_params Error %s',e)

def load_data():
    """Loading Data..."""
    df = pd.read_csv(r'interim_data\df_lemma.csv')
    return df

def vecotorize_text(df_text,max_features_params):
    """Convert Words to number (Vectorization)"""
    ## Fill np.nan values as Nothing. 
    df_text = df_text.fillna("").astype(str)
    ## Vectorization
    tfidf = TfidfVectorizer(smooth_idf=True,norm='l2',max_features=max_features_params)
    matrix = tfidf.fit_transform(df_text)
    return matrix

def train_test(df,matrix,test_size_params):
    y = df['target']
    X = matrix.toarray()
    X_train, X_test, y_train , y_test = train_test_split(X,y,test_size=test_size_params,random_state=27)
    return X_train,X_test,y_train,y_test

def model_build_prediction(x_train,x_test,y_train,y_test,n_estimator_params):
    ## Random forest model fitting
    rfc = RandomForestClassifier(n_estimators=n_estimator_params,random_state=27)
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

## Parameters Initialization
params = load_params(params_path='params.yaml')
test_size_params = params['model_building']['test_size']
max_features_params = params['model_building']['max_features']
n_estimator_params = params['model_building']['n_estimators']

##
df = load_data()
tfidf_matrix = vecotorize_text(df['text'],max_features_params)
X_train,X_test,y_train,y_test = train_test(df,tfidf_matrix,test_size_params)
model_report,model = model_build_prediction(X_train,X_test,y_train,y_test,n_estimator_params)
save_report(model_report,model)

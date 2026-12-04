import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
import os
import json
import pickle
import yaml
from dvclive import Live
from pathlib import Path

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
    accuracy = accuracy_score(y_test,y_pred_rfc)
    recall = recall_score(y_test,y_pred_rfc)
    precision = precision_score(y_test,y_pred_rfc)
    auc = roc_auc_score(y_test, y_pred_rfc)
    metrics_dict = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'auc': auc
        }
    return metrics_dict,rfc

def save_report(metrics_dict, model, reports_dir="reports"):
  output_dir = Path(reports_dir)
  output_dir.mkdir(parents=True, exist_ok=True)

  report_path = output_dir / "metrics.json"
  with open(report_path, "w", encoding="utf-8") as file:
    json.dump(metrics_dict, file, indent=4)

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

## Load data
df = load_data()

## Vectorize Text
tfidf_matrix = vecotorize_text(df['text'],max_features_params)

## Train Test Split
X_train,X_test,y_train,y_test = train_test(df,tfidf_matrix,test_size_params)

## Model Building and Reporting 
metrics_dict , model = model_build_prediction(X_train,X_test,y_train,y_test,n_estimator_params)

## Experiment Tracking using dvclive [using metrics as evaluation parameter]
params = load_params(params_path='params.yaml')
with Live(save_dvc_exp=True) as live:
        live.log_metric("accuracy", metrics_dict['accuracy'])
        live.log_metric("precision", metrics_dict['precision'])
        live.log_metric("recall", metrics_dict['recall'])
        live.log_metric("auc", metrics_dict['auc'])
        live.log_params(params)

## Save report       
save_report(metrics_dict,model)

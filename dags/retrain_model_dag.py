import datetime
import os
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib

from airflow import DAG
from airflow.operators.python import PythonOperator

default_args = {
    'owner': 'airflow',
    'start_date': datetime.datetime(2024, 1, 1),
    'retries': 1,
}

def load_data(**kwargs):
    df = pd.read_csv('/home/kuba/airflow/data/new_data.csv')
    print(f'Załadowano {len(df)} rekordów.')
    kwargs['ti'].xcom_push(key='data_path', value='/home/kuba/airflow/data/new_data.csv')

def retrain_model(**kwargs):
    df = pd.read_csv('/home/kuba/airflow/data/new_data.csv')
    X = df.drop('target', axis=1)
    y = df['target']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    clf = RandomForestClassifier(random_state=42)
    clf.fit(X_train, y_train)

    acc = accuracy_score(y_test, clf.predict(X_test))
    print(f'Accuracy: {acc:.4f}')

    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    os.makedirs('/home/kuba/airflow/models', exist_ok=True)
    model_path = f'/home/kuba/airflow/models/rf_model_{timestamp}.pkl'
    joblib.dump(clf, model_path)

    kwargs['ti'].xcom_push(key='model_path', value=model_path)
    kwargs['ti'].xcom_push(key='accuracy', value=acc)
    print(f'Model zapisany: {model_path}')

with DAG(
    'retrain_model_dag',
    default_args=default_args,
    schedule='@daily',
    catchup=False
) as dag:

    t1 = PythonOperator(task_id='load_data', python_callable=load_data)
    t2 = PythonOperator(task_id='retrain_model', python_callable=retrain_model)

    t1 >> t2
import datetime
import os
import shutil
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib

from airflow import DAG
from airflow.providers.standard.operators.python import PythonOperator

default_args = {
    'owner': 'airflow',
    'start_date': datetime.datetime(2024, 1, 1),
    'retries': 1,
}

PROD_MODEL_PATH = '/home/kuba/airflow/models/production/model.pkl'
DATA_PATH = '/home/kuba/airflow/data/new_data.csv'

def retrain_and_evaluate(**kwargs):
    df = pd.read_csv(DATA_PATH)
    X = df.drop('target', axis=1)
    y = df['target']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    clf = RandomForestClassifier(random_state=42)
    clf.fit(X_train, y_train)

    new_acc = accuracy_score(y_test, clf.predict(X_test))
    print(f'Nowy model accuracy: {new_acc:.4f}')

    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    os.makedirs('/home/kuba/airflow/models', exist_ok=True)
    model_path = f'/home/kuba/airflow/models/rf_model_{timestamp}.pkl'
    joblib.dump(clf, model_path)

    kwargs['ti'].xcom_push(key='new_model_path', value=model_path)
    kwargs['ti'].xcom_push(key='new_accuracy', value=new_acc)
    print(f'Model zapisany: {model_path}')

def compare_and_replace(**kwargs):
    ti = kwargs['ti']
    new_model_path = ti.xcom_pull(key='new_model_path', task_ids='retrain_and_evaluate')
    new_acc = ti.xcom_pull(key='new_accuracy', task_ids='retrain_and_evaluate')

    df = pd.read_csv(DATA_PATH)
    X = df.drop('target', axis=1)
    y = df['target']
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    old_acc = 0.0
    if os.path.exists(PROD_MODEL_PATH):
        old_clf = joblib.load(PROD_MODEL_PATH)
        old_acc = accuracy_score(y_test, old_clf.predict(X_test))
        print(f'Stary model accuracy: {old_acc:.4f}')
    else:
        print('Brak modelu produkcyjnego – pierwszy deployment.')

    if new_acc > old_acc:
        os.makedirs('/home/kuba/airflow/models/production', exist_ok=True)
        shutil.copy(new_model_path, PROD_MODEL_PATH)
        print(f'Zaktualizowano model produkcyjny. Accuracy: {new_acc:.4f}')
    else:
        print(f'Zachowano stary model. Stary: {old_acc:.4f}, Nowy: {new_acc:.4f}')

with DAG(
    'retrain_with_validation_dag',
    default_args=default_args,
    schedule='@daily',
    catchup=False
) as dag:

    t1 = PythonOperator(task_id='retrain_and_evaluate', python_callable=retrain_and_evaluate)
    t2 = PythonOperator(task_id='compare_and_replace', python_callable=compare_and_replace)

    t1 >> t2
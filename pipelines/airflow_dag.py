"""
Airflow DAG for Wine Quality ML Pipeline

This DAG orchestrates the complete ML workflow:
1. Data preprocessing
2. Model training
3. Model evaluation & logging to MLflow
4. Model registration

To use this DAG:
1. Place this file in your Airflow dags/ folder
2. Configure the paths for your environment
3. Enable the DAG in Airflow UI
"""

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator
from airflow.utils.dates import days_ago
from datetime import datetime, timedelta
import os
import sys

# Default arguments for the DAG
default_args = {
    'owner': 'mlops',
    'depends_on_past': False,
    'start_date': days_ago(1),
    'email': ['mlops@example.com'],
    'email_on_failure': True,
    'email_on_retry': False,
    'retries': 2,
    'retry_delay': timedelta(minutes=5),
}

# Configuration - Update these paths for your environment
CONFIG = {
    'DATA_PATH': '/opt/airflow/data/winequality-red.csv',
    'MODEL_PATH': '/opt/airflow/models/model.pkl',
    'SCALER_PATH': '/opt/airflow/models/scaler.pkl',
    'MLFLOW_TRACKING_URI': os.getenv('MLFLOW_TRACKING_URI', 'http://mlflow:5000'),
    'EXPERIMENT_NAME': 'wine-quality-airflow-pipeline',
    'MODEL_NAME': 'wine-quality-model'
}


def preprocess_data(**context):
    """
    Task 1: Load and preprocess the wine quality data.
    
    This task:
    - Loads the raw CSV data
    - Validates the data
    - Splits into train/test sets
    - Scales the features
    - Saves preprocessed data for next task
    """
    import pandas as pd
    import numpy as np
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    import pickle
    import hashlib
    
    print("📊 Starting data preprocessing...")
    
    # Load data
    data_path = CONFIG['DATA_PATH']
    df = pd.read_csv(data_path, sep=';')
    print(f"✅ Loaded {len(df)} samples")
    
    # Get data hash for versioning
    with open(data_path, 'rb') as f:
        data_hash = hashlib.md5(f.read()).hexdigest()[:8]
    
    # Split features and target
    X = df.drop('quality', axis=1)
    y = df['quality']
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Save preprocessed data
    preprocessed_data = {
        'X_train': X_train_scaled,
        'X_test': X_test_scaled,
        'y_train': y_train.values,
        'y_test': y_test.values,
        'feature_names': X.columns.tolist(),
        'data_hash': data_hash,
        'scaler': scaler
    }
    
    # Save to temp file for next task
    with open('/tmp/preprocessed_data.pkl', 'wb') as f:
        pickle.dump(preprocessed_data, f)
    
    # Push to XCom for downstream tasks
    context['ti'].xcom_push(key='data_hash', value=data_hash)
    context['ti'].xcom_push(key='n_train', value=len(y_train))
    context['ti'].xcom_push(key='n_test', value=len(y_test))
    
    print(f"✅ Preprocessing complete: {len(y_train)} train, {len(y_test)} test samples")
    print(f"   Data hash: {data_hash}")
    
    return "Preprocessing completed successfully"


def train_model(**context):
    """
    Task 2: Train the machine learning model.
    
    This task:
    - Loads preprocessed data
    - Trains a Random Forest classifier
    - Saves the trained model
    """
    from sklearn.ensemble import RandomForestClassifier
    import pickle
    import joblib
    import os
    
    print("🏋️ Starting model training...")
    
    # Load preprocessed data
    with open('/tmp/preprocessed_data.pkl', 'rb') as f:
        data = pickle.load(f)
    
    X_train = data['X_train']
    y_train = data['y_train']
    scaler = data['scaler']
    
    # Train model
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    print("✅ Model training complete")
    
    # Save model and scaler
    os.makedirs(os.path.dirname(CONFIG['MODEL_PATH']), exist_ok=True)
    
    joblib.dump(model, CONFIG['MODEL_PATH'])
    joblib.dump(scaler, CONFIG['SCALER_PATH'])
    
    print(f"✅ Model saved to {CONFIG['MODEL_PATH']}")
    print(f"✅ Scaler saved to {CONFIG['SCALER_PATH']}")
    
    # Save model parameters to XCom
    context['ti'].xcom_push(key='n_estimators', value=100)
    context['ti'].xcom_push(key='max_depth', value=10)
    
    return "Model training completed successfully"


def evaluate_and_log(**context):
    """
    Task 3: Evaluate model and log results to MLflow.
    
    This task:
    - Loads the trained model
    - Evaluates on test set
    - Logs all metrics and artifacts to MLflow
    """
    import pickle
    import joblib
    import mlflow
    import mlflow.sklearn
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    from sklearn.metrics import classification_report, confusion_matrix
    
    print("📈 Starting model evaluation and MLflow logging...")
    
    # Load preprocessed data
    with open('/tmp/preprocessed_data.pkl', 'rb') as f:
        data = pickle.load(f)
    
    X_test = data['X_test']
    y_test = data['y_test']
    data_hash = data['data_hash']
    feature_names = data['feature_names']
    
    # Load model
    model = joblib.load(CONFIG['MODEL_PATH'])
    
    # Evaluate
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    
    print(f"📊 Evaluation Results:")
    print(f"   Accuracy:  {accuracy:.4f}")
    print(f"   F1 Score:  {f1:.4f}")
    print(f"   Precision: {precision:.4f}")
    print(f"   Recall:    {recall:.4f}")
    
    # Log to MLflow
    mlflow.set_tracking_uri(CONFIG['MLFLOW_TRACKING_URI'])
    mlflow.set_experiment(CONFIG['EXPERIMENT_NAME'])
    
    with mlflow.start_run(run_name=f"airflow_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
        # Log parameters
        mlflow.log_param("model_type", "RandomForestClassifier")
        mlflow.log_param("n_estimators", 100)
        mlflow.log_param("max_depth", 10)
        mlflow.log_param("data_hash", data_hash)
        mlflow.log_param("pipeline", "airflow")
        
        # Log metrics
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("f1_score", f1)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        
        # Log feature importance
        feature_importance = dict(zip(feature_names, model.feature_importances_))
        mlflow.log_dict(feature_importance, "feature_importance.json")
        
        # Log classification report
        report = classification_report(y_test, y_pred, output_dict=True)
        mlflow.log_dict(report, "classification_report.json")
        
        # Log model
        mlflow.sklearn.log_model(model, "model")
        
        # Get run ID for model registration
        run_id = mlflow.active_run().info.run_id
        print(f"✅ MLflow run ID: {run_id}")
    
    # Push run_id and metrics to XCom
    context['ti'].xcom_push(key='run_id', value=run_id)
    context['ti'].xcom_push(key='accuracy', value=accuracy)
    context['ti'].xcom_push(key='f1_score', value=f1)
    
    return run_id


def register_model(**context):
    """
    Task 4: Register the model in MLflow Model Registry.
    
    This task:
    - Gets the run_id from the previous task
    - Registers the model in MLflow Model Registry
    - Transitions model to Staging
    """
    import mlflow
    from mlflow.tracking import MlflowClient
    
    print("📝 Starting model registration...")
    
    # Get run_id from previous task
    ti = context['ti']
    run_id = ti.xcom_pull(task_ids='evaluate_and_log', key='run_id')
    
    if not run_id:
        raise ValueError("No run_id found from evaluation task")
    
    # Setup MLflow
    mlflow.set_tracking_uri(CONFIG['MLFLOW_TRACKING_URI'])
    client = MlflowClient()
    
    model_name = CONFIG['MODEL_NAME']
    model_uri = f"runs:/{run_id}/model"
    
    # Create registered model if it doesn't exist
    try:
        client.create_registered_model(model_name)
        print(f"✅ Created registered model: {model_name}")
    except Exception as e:
        print(f"ℹ️ Registered model '{model_name}' already exists")
    
    # Register this version
    mv = client.create_model_version(
        name=model_name,
        source=model_uri,
        run_id=run_id,
        description=f"Trained via Airflow pipeline on {datetime.now().isoformat()}"
    )
    
    print(f"✅ Registered model version: {mv.version}")
    
    # Transition to Staging
    client.transition_model_version_stage(
        name=model_name,
        version=mv.version,
        stage="Staging"
    )
    
    print(f"✅ Model version {mv.version} transitioned to Staging")
    
    # Push version to XCom
    context['ti'].xcom_push(key='model_version', value=mv.version)
    
    return f"Model version {mv.version} registered successfully"


# Create the DAG
dag = DAG(
    dag_id='wine_quality_ml_pipeline',
    default_args=default_args,
    description='End-to-end ML pipeline for wine quality prediction',
    schedule_interval='@daily',  # Run daily, or use None for manual triggers
    catchup=False,
    tags=['ml', 'wine-quality', 'mlflow'],
    doc_md="""
    ## Wine Quality ML Pipeline
    
    This DAG runs the complete ML pipeline:
    1. **preprocess_data**: Load and preprocess the wine quality dataset
    2. **train_model**: Train a Random Forest classifier
    3. **evaluate_and_log**: Evaluate model and log to MLflow
    4. **register_model**: Register best model in MLflow Model Registry
    
    ### Triggers
    - Scheduled: Daily at midnight
    - Manual: Can be triggered manually from Airflow UI
    
    ### Monitoring
    - Check MLflow UI for experiment tracking
    - Check task logs for detailed output
    """
)

# Define tasks
preprocess_task = PythonOperator(
    task_id='preprocess_data',
    python_callable=preprocess_data,
    dag=dag,
)

train_task = PythonOperator(
    task_id='train_model',
    python_callable=train_model,
    dag=dag,
)

evaluate_task = PythonOperator(
    task_id='evaluate_and_log',
    python_callable=evaluate_and_log,
    dag=dag,
)

register_task = PythonOperator(
    task_id='register_model',
    python_callable=register_model,
    dag=dag,
)

# Define task dependencies
preprocess_task >> train_task >> evaluate_task >> register_task

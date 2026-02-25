"""
Airflow DAG for updating the documentation index.
Runs daily to check for documentation updates and rebuild the index.
"""

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import PythonOperator
from airflow.utils.dates import days_ago

# Default arguments for the DAG
default_args = {
    'owner': 'doc-assistant',
    'depends_on_past': False,
    'email': ['admin@example.com'],
    'email_on_failure': True,
    'email_on_retry': False,
    'retries': 2,
    'retry_delay': timedelta(minutes=5),
    'execution_timeout': timedelta(hours=1),
}

# DAG definition
dag = DAG(
    'update_documentation_index',
    default_args=default_args,
    description='Update FAISS index from Hugging Face documentation',
    schedule_interval='0 2 * * *',  # Run daily at 2 AM
    start_date=days_ago(1),
    catchup=False,
    tags=['doc-assistant', 'rag', 'index'],
)


def check_documentation_updates(**context):
    """
    Check if documentation has been updated.
    Returns True if updates are detected.
    """
    import hashlib
    import json
    from pathlib import Path
    
    import requests
    
    # URL to check for updates
    docs_url = "https://huggingface.co/docs/transformers/"
    
    try:
        response = requests.get(docs_url, timeout=30)
        response.raise_for_status()
        
        # Calculate hash of the page
        current_hash = hashlib.md5(response.content).hexdigest()
        
        # Load previous hash
        hash_file = Path("/app/data/index/docs_hash.json")
        previous_hash = None
        
        if hash_file.exists():
            with open(hash_file, 'r') as f:
                data = json.load(f)
                previous_hash = data.get('hash')
        
        # Save current hash
        hash_file.parent.mkdir(parents=True, exist_ok=True)
        with open(hash_file, 'w') as f:
            json.dump({
                'hash': current_hash,
                'timestamp': datetime.now().isoformat(),
            }, f)
        
        # Return True if hash changed or no previous hash
        has_updates = current_hash != previous_hash
        print(f"Documentation updates detected: {has_updates}")
        return has_updates
        
    except Exception as e:
        print(f"Error checking for updates: {e}")
        return True  # Assume updates on error


def build_index(**context):
    """
    Build the FAISS index from documentation.
    """
    import sys
    sys.path.insert(0, '/app')
    
    from src.pipelines.build_index import build_index
    
    stats = build_index(
        max_pages=100,
        chunk_size=512,
        chunk_overlap=50,
        skip_download=False,
    )
    
    print(f"Index built: {stats}")
    return stats


def notify_success(**context):
    """
    Send notification on successful index update.
    """
    print("Index update completed successfully!")
    # Add notification logic here (email, Slack, etc.)


def notify_failure(**context):
    """
    Send notification on failed index update.
    """
    print("Index update failed!")
    # Add notification logic here


# Task definitions
check_updates_task = PythonOperator(
    task_id='check_documentation_updates',
    python_callable=check_documentation_updates,
    dag=dag,
)

build_index_task = PythonOperator(
    task_id='build_index',
    python_callable=build_index,
    dag=dag,
)

notify_success_task = PythonOperator(
    task_id='notify_success',
    python_callable=notify_success,
    dag=dag,
)

notify_failure_task = PythonOperator(
    task_id='notify_failure',
    python_callable=notify_failure,
    trigger_rule='all_failed',
    dag=dag,
)

# Health check task
health_check_task = BashOperator(
    task_id='health_check',
    bash_command='curl -f http://api:8000/api/v1/health || exit 1',
    dag=dag,
)

# Task dependencies
check_updates_task >> build_index_task >> health_check_task >> notify_success_task
build_index_task >> notify_failure_task

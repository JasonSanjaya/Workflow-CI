import os
import json
from pathlib import Path
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

BASE = Path(__file__).resolve().parent

def main():
    data = pd.read_csv(BASE / 'wine_preprocessing.csv')
    X, y = data.drop(columns='target'), data['target']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, stratify=y, random_state=42)
    mlflow.set_tracking_uri(os.getenv('MLFLOW_TRACKING_URI', 'http://127.0.0.1:5000'))
    mlflow.set_experiment('Wine Classification - Baseline')
    mlflow.sklearn.autolog(log_models=True, log_input_examples=True, log_model_signatures=True)
    with mlflow.start_run(run_name='random-forest-baseline') as run:
        model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1)
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        scores = {'test_accuracy': accuracy_score(y_test,pred),
                  'test_precision_weighted': precision_score(y_test,pred,average='weighted',zero_division=0),
                  'test_recall_weighted': recall_score(y_test,pred,average='weighted',zero_division=0),
                  'test_f1_weighted': f1_score(y_test,pred,average='weighted',zero_division=0)}
        mlflow.log_metrics(scores)
        print(scores, 'RUN_ID=', run.info.run_id)
        if os.getenv('CI_EXPORT_DIR'):
            out = Path(os.environ['CI_EXPORT_DIR']); out.mkdir(parents=True, exist_ok=True)
            mlflow.sklearn.save_model(model, str(out/'model'), input_example=X_train.head(5), signature=mlflow.models.infer_signature(X_train, model.predict(X_train)))
            (out/'run_id.txt').write_text(run.info.run_id, encoding='utf-8')
            (out/'metrics.json').write_text(json.dumps(scores, indent=2), encoding='utf-8')

if __name__ == '__main__':
    main()

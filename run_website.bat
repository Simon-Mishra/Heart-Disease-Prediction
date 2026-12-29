@echo off
cd /d "%~dp0"
if not exist outputs\models\random_forest.joblib python run_all.py
start "" http://127.0.0.1:5000
python webapp\app.py
pause

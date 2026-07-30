@echo off
title AI Stock Ranker Software
echo ==================================================
echo  Starting AI Cross-Sectional Stock Ranker Engine
echo ==================================================
echo.

python run_backend.py

echo.
echo Launching Dashboard UI...
streamlit run app.py

pause
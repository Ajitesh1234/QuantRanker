@echo off
title QuantRanker
echo ==================================================
echo  QuantRanker: research run, live signals, dashboard
echo ==================================================
echo.
python -m quantranker run --update-readme
if errorlevel 1 goto :error
python -m quantranker signals
if errorlevel 1 goto :error
echo.
echo Launching dashboard...
streamlit run app.py
goto :end
:error
echo.
echo Something failed. Did you run:  pip install -e ".[dev]"  ?
:end
pause

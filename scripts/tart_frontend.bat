@echo off
REM Windows batch script to start frontend
echo ============================================================
echo   Cryptocurrency Analytics Dashboard
echo   Starting Streamlit Frontend...
echo ============================================================
echo.

REM Activate virtual environment if it exists
if exist .venv\Scripts\activate.bat (
    echo Activating virtual environment...
    call .venv\Scripts\activate.bat
)

REM Install streamlit if not present
python -c "import streamlit" 2>nul
if errorlevel 1 (
    echo Installing Streamlit...
    pip install streamlit plotly
)

REM Start streamlit
echo Starting dashboard...
echo.
streamlit run app.py --server.port=8501

pause

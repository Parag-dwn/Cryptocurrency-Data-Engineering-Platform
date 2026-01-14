
echo "============================================================"
echo "  Cryptocurrency Analytics Dashboard"
echo "  Starting Streamlit Frontend..."
echo "============================================================"
echo ""

# Activate virtual environment if it exists
if [ -d "venv" ]; then
    echo "Activating virtual environment..."
    source venv/bin/activate
elif [ -d ".venv" ]; then
    echo "Activating virtual environment..."
    source .venv/bin/activate
fi

# Install streamlit if not present
python -c "import streamlit" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "Installing Streamlit..."
    pip install streamlit plotly
fi

# Start streamlit
echo "Starting dashboard..."
echo ""
streamlit run app.py --server.port=8501


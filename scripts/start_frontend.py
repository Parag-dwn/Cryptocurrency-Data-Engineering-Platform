
import subprocess
import sys
from pathlib import Path

def check_streamlit_installed():
    """Check if streamlit is installed"""
    try:
        import streamlit
        return True
    except ImportError:
        return False

def install_streamlit():
    """Install streamlit if not present"""
    print("Installing Streamlit...")
    subprocess.run([sys.executable, "-m", "pip", "install", "streamlit", "plotly"])

def main():
    print("="*60)
    print("  Cryptocurrency Analytics Dashboard")
    print("  Starting Streamlit Frontend...")
    print("="*60)
    
    # Check if streamlit is installed
    if not check_streamlit_installed():
        print("\nStreamlit not found. Installing...")
        install_streamlit()
    
    # Start streamlit
    app_path = Path(__file__).parent.parent / "app.py"
    
    if not app_path.exists():
        print(f"\nError: app.py not found at {app_path}")
        print("Please ensure app.py is in the project root directory")
        return 1
    
    print(f"\nStarting dashboard from: {app_path}")
    print("\nThe dashboard will open in your browser.")
    print("Press Ctrl+C to stop the server.\n")
    
    # Run streamlit
    subprocess.run([
        sys.executable, "-m", "streamlit", "run", 
        str(app_path),
        "--server.port=8501",
        "--server.address=localhost"
    ])

if __name__ == "__main__":
    sys.exit(main())


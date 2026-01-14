

import subprocess
import sys
from pathlib import Path

def create_sample_data():
    """Create sample data if none exists"""
    print("Checking for data...")
    
    data_dir = Path("./data/raw")
    csv_files = list(data_dir.glob("*.csv"))
    
    if not csv_files:
        print("No data found. Creating sample data...")
        subprocess.run([sys.executable, "scripts/create_sample_data.py"])
        print("✓ Sample data created")
    else:
        print(f"✓ Found {len(csv_files)} data files")

def run_simple_pipeline():
    """Run simplified pipeline"""
    print("\nRunning data pipeline...")
    result = subprocess.run([sys.executable, "scripts/run_pipeline_simple.py"])
    
    if result.returncode == 0:
        print("✓ Pipeline completed successfully")
        return True
    else:
        print("✗ Pipeline failed")
        return False

def start_dashboard():
    """Start the dashboard"""
    print("\nStarting dashboard...")
    subprocess.run([sys.executable, "-m", "streamlit", "run", "app.py"])

def main():
    print("="*60)
    print("  Crypto Analytics Platform - Quick Demo")
    print("="*60)
    
    # Step 1: Ensure data exists
    create_sample_data()
    
    # Step 2: Run pipeline
    success = run_simple_pipeline()
    
    if not success:
        print("\nWarning: Pipeline had issues, but continuing to dashboard...")
    
    # Step 3: Start dashboard
    start_dashboard()

if __name__ == "__main__":
    main()
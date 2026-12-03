"""Install project dependencies once: python -m pip install -r requirements.txt"""
import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
print("All packages ready.")

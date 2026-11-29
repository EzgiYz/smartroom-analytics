import sys
import pyspark
import numpy
import pandas
import kafka
import streamlit
import plotly
import pyarrow
import sklearn
import matplotlib
import seaborn

print("=" * 50)
print("SMARTROOM ANALYTICS - ENVIRONMENT TEST")
print("=" * 50)

print(f"Python       : {sys.version.split()[0]}")
print(f"PySpark      : {pyspark.__version__}")
print(f"NumPy        : {numpy.__version__}")
print(f"Pandas       : {pandas.__version__}")
print(f"Kafka Python : {kafka.__version__}")
print(f"Streamlit    : {streamlit.__version__}")
print(f"Plotly       : {plotly.__version__}")
print(f"PyArrow      : {pyarrow.__version__}")
print(f"Scikit-learn : {sklearn.__version__}")
print(f"Matplotlib   : {matplotlib.__version__}")
print(f"Seaborn      : {seaborn.__version__}")

print("=" * 50)
print("SUCCESS: All libraries imported successfully.")
print("=" * 50)

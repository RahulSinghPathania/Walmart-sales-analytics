🛒 Walmart Sales Analytics

<p align="center">
<a href="https://walmart-sales-analytics-2026.streamlit.app/">
<img src="https://img.shields.io/badge/Live%20Demo-Open%20App-00C853?style=for-the-badge&logo=streamlit&logoColor=white" />
</a>
<a href="https://github.com/RahulSinghPathania/Walmart-sales-analytics">
<img src="https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github&logoColor=white" />
</a>
</p>

<p align="center">
<b>Walmart Sales Analytics & Weekly Sales Forecasting</b>
<br/>
An interactive analytics dashboard built with Python, Streamlit and Machine Learning.
</p>

🚀 Live Application

🔗 Explore Walmart Sales Analytics

📂 View Source Code

📊 Project Overview

Walmart Sales Analytics is an interactive data analytics and machine learning application designed to explore Walmart's historical weekly sales data and forecast future sales.

The application provides an interactive dashboard with sales performance metrics, store comparisons, monthly trends, holiday sales analysis, and correlation insights.

It also includes a Machine Learning-based weekly sales forecasting system powered by a Random Forest Regressor.

✨ Features
📈 Sales Analytics Dashboard
Total Sales
Average Weekly Sales per Store
Holiday Week Sales Uplift
Number of Selected Stores
Weekly Sales Trends
Top 10 Stores by Average Weekly Sales
Average Monthly Sales
Holiday vs Regular Week Comparison
Correlation Analysis
🔍 Interactive Filters
Filter sales by individual stores.
Select custom date ranges.
Explore filtered sales data.
Dynamically update dashboard metrics and visualizations.
🤖 Weekly Sales Forecasting
Random Forest Regression Model.
Store-specific sales prediction.
Custom week selection.
Holiday week selection.
Temperature input.
Fuel price input.
CPI input.
Unemployment rate input.
Predicted sales compared with historical store averages.
Historical sales visualization with prediction markers.
🧠 Machine Learning Model

The application uses a Random Forest Regressor to predict weekly sales.

Model Parameters:

Parameter	Value
Algorithm	Random Forest Regressor
Number of Estimators	200
Minimum Samples per Leaf	3
Random State	42
Parallel Processing	Enabled
Model Input Features
Store
Holiday_Flag
Temperature
Fuel_Price
CPI
Unemployment
Month
Week
Model Evaluation

The model uses historical data before 2012 for training and 2012 data for testing.

Evaluation metrics:

R² Score
Mean Absolute Error (MAE)
Mean Absolute Percentage Error (MAPE)

The final model is retrained using the complete dataset and saved as walmart_model.joblib.

🛠️ Tech Stack
Technology	Usage
Python	Programming Language
Streamlit	Interactive Web Dashboard
Pandas	Data Processing
NumPy	Numerical Computing
Plotly	Interactive Visualizations
Scikit-learn	Machine Learning
Random Forest	Sales Forecasting
Joblib	Model Serialization
📁 Project Structure
text
Walmart-sales-analytics/
│
├── app.py
├── train.py
├── Walmart_Sales.csv
├── walmart_model.joblib
├── requirements.txt
├── config.toml
└── README.md

⚙️ Installation & Setup
1. Clone the Repository
bash
git clone https://github.com/RahulSinghPathania/Walmart-sales-analytics.git

2. Navigate to the Project Folder
bash
cd Walmart-sales-analytics

3. Create a Virtual Environment
bash
python -m venv venv


Activate the environment:

Windows

bash
venv\Scripts\activate


macOS / Linux

bash
source venv/bin/activate

4. Install Dependencies
bash
pip install -r requirements.txt

5. Run the Application
bash
streamlit run app.py


Open the application at:

text
http://localhost:8501

🔄 Train the Model

To train the Random Forest model again, execute:

bash
python train.py


The script generates the trained model:

text
walmart_model.joblib

👨‍💻 Author

Rahul Singh Pathania

GitHub: RahulSinghPathania
Project Repository: Walmart Sales Analytics
Live Application: Streamlit Dashboard

<p align="center">
<b>⭐ If you like this project, consider giving it a star on GitHub!</b>
</p>

<p align="center">
Made with ❤️ using Python, Streamlit & Machine Learning.
</p>

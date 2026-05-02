# 🏡 House Price Prediction using Regression Models

## 📌 Project Overview
This project is a machine learning regression system that predicts house prices based on property features such as area, bedrooms, bathrooms, age of property, parking availability, location, and furnishing status. The system is fully automated, generating dataset, training the model, saving outputs, and visualizing results through a Streamlit web application.

## 🎯 Objective
To build an end-to-end industry-style machine learning pipeline that demonstrates regression modeling, feature engineering, data visualization, and deployment using Streamlit.

## 🧠 Problem Statement
Real estate pricing is complex and influenced by multiple factors. Manual estimation often leads to inaccurate pricing. This project solves the problem by using machine learning to predict accurate house prices based on historical patterns.

## 🏗️ Project Architecture
Data Generation → Data Preprocessing → Label Encoding → Model Training (Random Forest Regressor) → Prediction → Visualization → Output Storage

## ⚙️ Tech Stack
- Python  
- Pandas  
- NumPy  
- Scikit-learn  
- Matplotlib  
- Seaborn  
- Streamlit  
- Joblib  

## 📊 Features Used
- Area (sq ft)  
- Bedrooms  
- Bathrooms  
- Age of Property  
- Parking  
- Location (Urban / Suburban / Rural)  
- Furnishing Status  

## 🤖 Machine Learning Model
- Random Forest Regressor  
- Label Encoding for categorical features  
- Train-Test free full dataset training (for demo simulation)  

## 📈 Outputs Generated
- Predicted house price  
- Price distribution graph  
- Feature correlation heatmap  
- Text report (outputs/results.txt)  
- Saved charts (images folder)  
- Trained model file (.pkl)  

## 📂 Project Structure
House-Price-Prediction/  
├── data/ (auto-generated dataset)  
├── models/ (saved ML model)  
├── outputs/ (prediction report)  
├── images/ (generated visualizations)  
├── app.py (Streamlit application)  
├── requirements.txt  
├── README.md  

## 🚀 How to Run
pip install -r requirements.txt  
streamlit run app.py  

## 💡 Demo Inputs
- Area: 1800  
- Bedrooms: 3  
- Bathrooms: 2  
- Age: 8  
- Parking: 1  
- Location: Suburban  
- Furnished: Yes  

## 📌 Key Highlights
- Fully automated ML pipeline  
- No manual dataset required  
- Real-time prediction system  
- Auto-generated reports and charts  
- Professional Streamlit UI with clean neon-themed design  

## 📷 Visual Outputs
- Price distribution chart saved in images folder  
- Correlation heatmap saved in images folder  

## 🎯 Learning Outcomes
- Regression modeling  
- Feature encoding  
- End-to-end ML pipeline design  
- Model deployment using Streamlit  
- Data visualization techniques  

## 📌 Future Enhancements
- FastAPI backend integration  
- Cloud deployment (Render/Streamlit Cloud)  
- Advanced ensemble models (XGBoost)  
- Real dataset integration  
- Dashboard analytics upgrade  
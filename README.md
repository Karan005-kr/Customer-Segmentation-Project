# Customer Segmentation using PCA & K-Means Clustering

## Overview

This project applies Unsupervised Machine Learning techniques to segment customers based on their demographic information, purchasing behavior, and campaign interactions.

The objective is to identify meaningful customer groups that can help businesses design targeted marketing strategies and improve customer engagement.

---

## Dataset

The dataset contains customer information such as:

* Income
* Education
* Marital Status
* Product Spending
* Purchase History
* Campaign Responses
* Website Visits
* Customer Recency

Total Records: **2,240 Customers**

---

## Project Workflow

### 1. Data Cleaning

* Handled missing values
* Removed unrealistic outliers
* Processed date features
* Created customer behavior metrics

### 2. Feature Engineering

Generated important features including:

* Age
* Total Spend
* Total Purchases
* Spend Per Purchase
* Customer Tenure
* Campaign Acceptances
* Purchase Channel Shares

### 3. Dimensionality Reduction

Applied **Principal Component Analysis (PCA)** to reduce feature dimensionality while preserving maximum variance.

### 4. Customer Segmentation

Implemented **K-Means Clustering** and evaluated multiple values of K using:

* Elbow Method
* Silhouette Score

Selected Optimal Clusters: **K = 4**

### 5. Persona Creation

Translated clusters into business-friendly customer personas.

---

## Customer Personas

### Premium Loyalists

* High income customers
* Highest spending behavior
* Strong campaign response
* Valuable long-term customers

### Affluent Omnichannel Buyers

* Purchase across multiple channels
* Moderate to high spending
* Strong engagement

### Deal-Driven Families

* Family-oriented customers
* Sensitive to discounts and offers
* Respond well to promotions

### Low-Value Browsers

* Low spending behavior
* Frequent browsing activity
* Low campaign engagement

---

## Results

* Customers Analyzed: **2,240**
* Customers Modeled: **2,236**
* Customer Segments Identified: **4**
* PCA Variance Explained (First 3 Components): **43.6%**

Key Outcome:
The project successfully identified distinct customer groups and generated actionable marketing insights for business decision-making.

---

## Technologies Used

* Python
* Pandas
* NumPy
* PCA
* K-Means Clustering
* Data Analysis
* Data Visualization

---

## Generated Outputs

* clustered_customers.csv
* persona_summary.csv
* model_selection_metrics.csv
* pca_explained_variance.csv
* run_summary.json
* Project_3_Customer_Segmentation_Report.pdf
* charts/

---

## Author

**Karan Kumar**

B.Tech CSE (AI & ML)

Aspiring Data Scientist & Machine Learning Enthusiast

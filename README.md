# AI Dashboard Generator

An AI-powered Business Intelligence Dashboard inspired by Power BI and Tableau.

## Overview

AI Dashboard Generator is a smart analytics platform that allows users to upload datasets and automatically generate interactive dashboards, charts, KPI metrics, and AI-generated insights.

The application helps users analyze data visually without requiring advanced technical or programming skills.

---

## Features

### Data Upload
- Upload CSV, Excel, or JSON datasets
- Automatic dataset processing

### Interactive Dashboard
- KPI cards
- Dynamic filtering
- Multi-chart visualization
- Responsive dashboard layout

### Custom Chart Builder
Users can:
- Select X-axis column
- Select Y-axis column
- Choose chart type
    - Bar Chart
    - Line Chart
    - Pie Chart
    - Histogram

### AI Insights
- AI-generated business insights using Gemini AI
- Dataset summarization
- Intelligent pattern detection

### Ask Your Data
Natural language query system:
- "Show top 10 sales"
- "Display highest revenue categories"
- "Find average profit"

### Export Support
- Export dashboard reports
- PDF report generation

### Advanced Analytics
- Trend prediction
- Smart recommendations
- Data-driven insights

---

## Technologies Used

### Backend
- Flask
- Python

### Data Processing
- Pandas
- NumPy

### Visualization
- Plotly

### Frontend
- HTML
- Tailwind CSS
- JavaScript

### AI Integration
- Google Gemini AI

---

## Project Structure

```bash
AI_Dashboard/
│
├── app.py
├── requirements.txt
├── .env
├── README.md
│
├── templates/
│   └── index.html
│
├── static/
│   ├── style.css
│   └── script.js
│
├── uploads/
│
└── exports/

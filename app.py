import io
import json
import os
from datetime import datetime

from dotenv import load_dotenv
import google.generativeai as genai
import pandas as pd
import plotly
import plotly.express as px
from flask import Flask, render_template, request, send_file
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from sklearn.linear_model import LinearRegression

load_dotenv()
app = Flask(__name__)

ALLOWED_EXTENSIONS = {'csv', 'xls', 'xlsx'}
DASHBOARD_STATE = {
    'original_df': None,
    'categorical_columns': [],
    'date_columns': [],
    'numeric_columns': [],
    'categorical_options': {},
}


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def safe_plotly_json(fig):
    return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)


def detect_date_columns(df):
    date_cols = []
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            date_cols.append(col)
            continue
        if df[col].dtype == object:
            parsed = pd.to_datetime(df[col], errors='coerce', infer_datetime_format=True)
            if parsed.notna().mean() > 0.8:
                df[col] = parsed
                date_cols.append(col)
    return date_cols


def make_unique_columns(columns):
    counts = {}
    unique_columns = []
    for col in columns:
        if col in counts:
            counts[col] += 1
            unique_columns.append(f"{col}_{counts[col]}")
        else:
            counts[col] = 0
            unique_columns.append(col)
    return unique_columns


def build_categorical_options(df):
    options = {}
    for col in df.select_dtypes(include=['object', 'category']).columns:
        values = df[col].fillna('Missing').astype(str).value_counts().head(50).index.tolist()
        options[col] = ['All'] + values
    return options


def apply_filters(df, filters):
    filtered = df
    for col, selected in filters.items():
        if selected and selected != 'All':
            filtered = filtered[filtered[col].fillna('Missing').astype(str) == selected]
    return filtered


def calculate_kpis(df):
    numeric_df = df.select_dtypes(include='number')
    return {
        'total_rows': len(df),
        'total_columns': df.shape[1],
        'average_numeric': round(numeric_df.stack().mean(), 2) if not numeric_df.empty else None,
        'max_value': round(numeric_df.max().max(), 2) if not numeric_df.empty else None,
    }


def build_line_chart_with_prediction(df, date_columns, numeric_df):
    date_col = date_columns[0]
    y_col = numeric_df.columns[0]
    series = df[[date_col, y_col]].dropna().sort_values(date_col)
    if len(series) < 3:
        fig = px.line(
            series,
            x=date_col,
            y=y_col,
            title=f'{y_col} over time',
            labels={date_col: date_col, y_col: y_col},
        )
        fig.update_layout(margin=dict(t=40, b=30, l=20, r=20))
        return {
            'figure': fig,
            'summary': f'Line chart shows {y_col} over time.',
            'trend_text': 'Not enough data for a reliable prediction.',
        }

    freq = pd.infer_freq(series[date_col]) or 'D'
    try:
        future_dates = pd.date_range(series[date_col].max(), periods=8, freq=freq)[1:]
    except ValueError:
        future_dates = pd.date_range(series[date_col].max(), periods=8, freq='D')[1:]

    X = series[date_col].map(pd.Timestamp.toordinal).values.reshape(-1, 1)
    y = series[y_col].values
    model = LinearRegression()
    model.fit(X, y)
    future_X = future_dates.map(pd.Timestamp.toordinal).values.reshape(-1, 1)
    predictions = model.predict(future_X)

    fig = px.line(
        series,
        x=date_col,
        y=y_col,
        title=f'{y_col} over time with forecast',
        labels={date_col: date_col, y_col: y_col},
    )
    fig.add_scatter(
        x=future_dates,
        y=predictions,
        mode='lines+markers',
        name='Forecast',
        line=dict(dash='dash', color='#f97316'),
        marker=dict(size=6),
    )
    fig.update_layout(margin=dict(t=40, b=30, l=20, r=20), legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1))

    slope = float(model.coef_[0])
    if slope > 0:
        trend_text = f'Prediction shows an upward trend for {y_col} over the next {len(future_dates)} periods.'
    elif slope < 0:
        trend_text = f'Prediction shows a downward trend for {y_col} over the next {len(future_dates)} periods.'
    else:
        trend_text = f'Prediction suggests a stable trend for {y_col} over the next {len(future_dates)} periods.'

    return {
        'figure': fig,
        'summary': f'Line chart includes forecasted values for {y_col} using linear regression.',
        'trend_text': trend_text,
    }


def build_plotly_charts(df, date_columns):
    numeric_df = df.select_dtypes(include='number')
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    bar_chart = None
    pie_chart = None
    histogram_chart = None
    line_chart = None
    chart_summary = []
    trend_text = None

    if not df.empty:
        if categorical_cols:
            category_col = categorical_cols[0]
            category_label = category_col if category_col != 'count' else 'category_value'
            category_counts = (
                df[category_col]
                .fillna('Missing')
                .astype(str)
                .value_counts()
                .rename_axis(category_label)
                .reset_index(name='count')
                .head(10)
            )
            bar_chart = safe_plotly_json(
                px.bar(
                    category_counts,
                    x=category_label,
                    y='count',
                    title=f'Top {category_col} values',
                    labels={category_label: category_col, 'count': 'Count'},
                ).update_layout(margin=dict(t=40, b=30, l=20, r=20))
            )
            pie_chart = safe_plotly_json(
                px.pie(
                    category_counts,
                    names=category_label,
                    values='count',
                    title=f'{category_col} distribution',
                ).update_traces(textposition='inside', textinfo='percent+label').update_layout(margin=dict(t=40, b=30, l=20, r=20))
            )
            chart_summary.append(f'Bar chart and pie chart show the top values for {category_col}.')
        elif not numeric_df.empty:
            numeric_col = numeric_df.columns[0]
            numeric_label = numeric_col if numeric_col != 'count' else 'numeric_value'
            value_counts = (
                df[numeric_col]
                .dropna()
                .round(2)
                .astype(str)
                .value_counts()
                .rename_axis(numeric_label)
                .reset_index(name='count')
                .head(10)
            )
            bar_chart = safe_plotly_json(
                px.bar(
                    value_counts,
                    x=numeric_label,
                    y='count',
                    title=f'{numeric_col} frequency',
                    labels={numeric_label: numeric_col, 'count': 'Count'},
                ).update_layout(margin=dict(t=40, b=30, l=20, r=20))
            )
            pie_chart = safe_plotly_json(
                px.pie(
                    value_counts,
                    names=numeric_label,
                    values='count',
                    title=f'{numeric_col} distribution',
                ).update_traces(textposition='inside', textinfo='percent+label').update_layout(margin=dict(t=40, b=30, l=20, r=20))
            )
            chart_summary.append(f'Bar chart and pie chart display value frequency for {numeric_col}.')
        else:
            bar_chart = safe_plotly_json(
                px.bar(title='No categorical or numeric data found').update_layout(margin=dict(t=40, b=30, l=20, r=20))
            )
            pie_chart = safe_plotly_json(
                px.pie(names=['No data'], values=[1], title='No categorical data available').update_layout(margin=dict(t=40, b=30, l=20, r=20))
            )
            chart_summary.append('No chart data available for preview.')

        if not numeric_df.empty:
            numeric_col = numeric_df.columns[0]
            histogram_chart = safe_plotly_json(
                px.histogram(
                    df,
                    x=numeric_col,
                    title=f'{numeric_col} distribution',
                    nbins=20,
                ).update_layout(margin=dict(t=40, b=30, l=20, r=20))
            )
            chart_summary.append(f'Histogram illustrates the distribution of {numeric_col}.')

        if date_columns and not numeric_df.empty:
            line_result = build_line_chart_with_prediction(df, date_columns, numeric_df)
            line_chart = safe_plotly_json(line_result['figure'])
            trend_text = line_result['trend_text']
            chart_summary.append(line_result['summary'])

    return bar_chart, pie_chart, histogram_chart, line_chart, chart_summary, trend_text


def build_manual_chart(df, x_axis, y_axis, chart_type):
    chart_type = (chart_type or '').lower()
    bar_chart = pie_chart = histogram_chart = line_chart = None
    chart_summary = []
    trend_text = None

    numeric_columns = df.select_dtypes(include='number').columns.tolist()
    if chart_type not in {'bar', 'line', 'pie', 'histogram'}:
        chart_summary.append('Invalid chart type selected.')
        return bar_chart, pie_chart, histogram_chart, line_chart, chart_summary, trend_text

    if chart_type == 'histogram':
        if y_axis not in numeric_columns:
            chart_summary.append('Please select a numeric Y-axis column for histogram.')
            return bar_chart, pie_chart, histogram_chart, line_chart, chart_summary, trend_text
        fig = px.histogram(df, x=y_axis, title=f'{y_axis} distribution', nbins=20)
        histogram_chart = safe_plotly_json(fig.update_layout(margin=dict(t=40, b=30, l=20, r=20)))
        chart_summary.append(f'Custom histogram for {y_axis}.')
        return bar_chart, pie_chart, histogram_chart, line_chart, chart_summary, trend_text

    if x_axis not in df.columns or y_axis not in df.columns:
        chart_summary.append('Selected columns are not available in the dataset.')
        return bar_chart, pie_chart, histogram_chart, line_chart, chart_summary, trend_text

    if y_axis not in numeric_columns:
        chart_summary.append('Y-axis should be a numeric column.')
        return bar_chart, pie_chart, histogram_chart, line_chart, chart_summary, trend_text

    if chart_type == 'bar':
        fig = px.bar(df, x=x_axis, y=y_axis, title=f'{y_axis} by {x_axis}')
        bar_chart = safe_plotly_json(fig.update_layout(margin=dict(t=40, b=30, l=20, r=20)))
        chart_summary.append(f'Custom bar chart for {y_axis} by {x_axis}.')
    elif chart_type == 'line':
        fig = px.line(df, x=x_axis, y=y_axis, title=f'{y_axis} over {x_axis}')
        line_chart = safe_plotly_json(fig.update_layout(margin=dict(t=40, b=30, l=20, r=20)))
        chart_summary.append(f'Custom line chart for {y_axis} over {x_axis}.')
    elif chart_type == 'pie':
        fig = px.pie(df, names=x_axis, values=y_axis, title=f'{y_axis} share by {x_axis}')
        pie_chart = safe_plotly_json(fig.update_traces(textposition='inside', textinfo='percent+label').update_layout(margin=dict(t=40, b=30, l=20, r=20)))
        chart_summary.append(f'Custom pie chart for {y_axis} share by {x_axis}.')

    return bar_chart, pie_chart, histogram_chart, line_chart, chart_summary, trend_text


def call_openai(prompt, max_tokens=250):
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        raise EnvironmentError('OPENAI_API_KEY is not set.')

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel('models/gemini-1.5-mini')
    chat = model.start_chat()

    try:
        response = chat.send_message(
            prompt,
            generation_config=genai.GenerationConfig(
                temperature=0.3,
                max_output_tokens=max_tokens,
            ),
        )
    except Exception as exc:
        raise RuntimeError(f'Gemini request failed: {exc}') from exc

    output_text = getattr(response, 'text', None)
    if output_text:
        return output_text.strip()

    return ''


def build_dataset_summary(df, filters):
    rows, cols = df.shape
    numeric_cols = df.select_dtypes(include='number').columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    date_cols = detect_date_columns(df.copy())

    summary_lines = [
        f'The dataset contains {rows} rows and {cols} columns.',
        f'Numeric columns: {", ".join(numeric_cols) if numeric_cols else "none"}.',
        f'Categorical columns: {", ".join(categorical_cols) if categorical_cols else "none"}.',
        f'Date columns: {", ".join(date_cols) if date_cols else "none"}.',
    ]

    if categorical_cols:
        for col in categorical_cols[:3]:
            values = df[col].fillna('Missing').astype(str).value_counts().head(5).index.tolist()
            summary_lines.append(f'Top values for {col}: {", ".join(values)}.')

    if filters:
        active_filters = [f'{col}={value}' for col, value in filters.items() if value and value != 'All']
        if active_filters:
            summary_lines.append(f'Active filters: {", ".join(active_filters)}.')

    return '\n'.join(summary_lines)


def parse_insight_text(content):
    if not content:
        return {
            'trends': ['Unable to generate insights at this time.'],
            'anomalies': ['Unable to generate insights at this time.'],
            'top_performers': ['Unable to generate insights at this time.'],
            'summary': ['Unable to generate insights at this time.'],
        }

    try:
        parsed = json.loads(content)
        return {
            'trends': parsed.get('trends', []),
            'anomalies': parsed.get('anomalies', []),
            'top_performers': parsed.get('top_performers', []),
            'summary': parsed.get('summary_observations', []),
        }
    except ValueError:
        sections = {'trends': [], 'anomalies': [], 'top_performers': [], 'summary': []}
        current = None
        for line in content.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            heading = stripped.lower()
            if heading.startswith('trends'):
                current = 'trends'
                continue
            if heading.startswith('anomalies'):
                current = 'anomalies'
                continue
            if heading.startswith('top'):
                current = 'top_performers'
                continue
            if heading.startswith('summary'):
                current = 'summary'
                continue
            if current:
                if stripped.startswith('-'):
                    sections[current].append(stripped.lstrip('- ').strip())
                else:
                    sections[current].append(stripped)

        if not any(sections.values()):
            return {
                'trends': ['Unable to parse AI insights.'],
                'anomalies': ['Unable to parse AI insights.'],
                'top_performers': ['Unable to parse AI insights.'],
                'summary': [content.strip() or 'No insight text returned.'],
            }

        return {k: sections[k] if sections[k] else ['No insights available.'] for k in sections}


def generate_ai_insights(df, filters):
    default_insights = {
        'trends': ['Upload a dataset to generate insights.'],
        'anomalies': ['Upload a dataset to generate insights.'],
        'top_performers': ['Upload a dataset to generate insights.'],
        'summary': ['Upload a dataset to generate insights.'],
    }

    if df.empty:
        return default_insights

    try:
        summary = build_dataset_summary(df, filters)
        prompt = (
            'You are a business intelligence analyst. Review the dataset summary below and provide 3-5 short business insights. '
            'Organize your response into four sections with headings: Trends, Anomalies, Top Performers, and Summary Observations. '
            'Use bullet points under each heading and keep each insight concise. If you cannot separate into all sections, place the remaining insights under Summary Observations.\n\n'
            f'Dataset summary:\n{summary}\n'
        )
        response = call_openai(prompt, max_tokens=250)
        insights = parse_insight_text(response)
        return insights
    except Exception as exc:
        print(f'AI insight generation error: {exc}')
        return {
            'trends': ['Unable to generate insights at this time.'],
            'anomalies': ['Unable to generate insights at this time.'],
            'top_performers': ['Unable to generate insights at this time.'],
            'summary': ['Unable to generate insights at this time.'],
        }


def ask_data_question(df, filters, question):
    if df.empty or not question:
        return 'Ask a question after uploading a dataset and selecting filters.'

    try:
        summary = build_dataset_summary(df, filters)
        prompt = (
            'You are a data assistant. Answer the user question based only on the dataset summary below. Keep your answer clear and concise.\n\n'
            f'Dataset summary:\n{summary}\n\nQuestion: {question}\nAnswer:'
        )
        return call_openai(prompt, max_tokens=250)
    except Exception as exc:
        return f'Could not process the question. {str(exc)}'


def create_pdf_report(kpis, insights, chart_summary, selected_filters):
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)
    width, height = letter
    margin = 50
    y = height - margin

    c.setFont('Helvetica-Bold', 18)
    c.drawString(margin, y, 'AI Dashboard Report')
    y -= 25
    c.setFont('Helvetica', 10)
    c.drawString(margin, y, f'Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
    y -= 20

    c.setFont('Helvetica-Bold', 12)
    c.drawString(margin, y, 'Filters')
    y -= 16
    c.setFont('Helvetica', 10)
    if selected_filters:
        for key, value in selected_filters.items():
            c.drawString(margin + 10, y, f'{key}: {value}')
            y -= 14
            if y < margin:
                c.showPage()
                y = height - margin
    else:
        c.drawString(margin + 10, y, 'No filters applied')
        y -= 14

    y -= 10
    c.setFont('Helvetica-Bold', 12)
    c.drawString(margin, y, 'KPI Summary')
    y -= 16
    c.setFont('Helvetica', 10)
    c.drawString(margin + 10, y, f'Total rows: {kpis.get("total_rows", "-")}')
    y -= 14
    c.drawString(margin + 10, y, f'Total columns: {kpis.get("total_columns", "-")}')
    y -= 14
    c.drawString(margin + 10, y, f'Average numeric: {kpis.get("average_numeric", "N/A")}')
    y -= 14
    c.drawString(margin + 10, y, f'Maximum value: {kpis.get("max_value", "N/A")}')
    y -= 20

    c.setFont('Helvetica-Bold', 12)
    c.drawString(margin, y, 'Chart Summary')
    y -= 16
    c.setFont('Helvetica', 10)
    if chart_summary:
        for line in chart_summary:
            text = c.beginText(margin + 10, y)
            text.textLine(f'• {line}')
            c.drawText(text)
            y -= 14
            if y < margin:
                c.showPage()
                y = height - margin
    else:
        c.drawString(margin + 10, y, 'No chart summary available.')
        y -= 14

    y -= 10
    c.setFont('Helvetica-Bold', 12)
    c.drawString(margin, y, 'AI Insights')
    y -= 16
    c.setFont('Helvetica', 10)
    for section, items in insights.items():
        c.setFont('Helvetica-Bold', 11)
        c.drawString(margin + 10, y, section.replace('_', ' ').title())
        y -= 14
        c.setFont('Helvetica', 10)
        for item in items:
            text = c.beginText(margin + 20, y)
            text.textLine(f'• {item}')
            c.drawText(text)
            y -= 14
            if y < margin:
                c.showPage()
                y = height - margin
        y -= 8

    c.save()
    buffer.seek(0)
    return buffer


def load_dataframe(uploaded_file):
    filename = uploaded_file.filename.lower()
    if filename.endswith('.csv'):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)

    if df.columns.duplicated().any():
        df.columns = make_unique_columns(df.columns.tolist())
    return df


@app.route('/', methods=['GET', 'POST'])
def index():
    error = None
    preview_columns = []
    preview_rows = []
    kpis = {}
    bar_chart = None
    pie_chart = None
    histogram_chart = None
    line_chart = None
    chart_summary = []
    trend_text = None
    insights = {
        'trends': ['Upload a dataset to generate insights.'],
        'anomalies': ['Upload a dataset to generate insights.'],
        'top_performers': ['Upload a dataset to generate insights.'],
        'summary': ['Upload a dataset to generate insights.'],
    }
    ai_response = None
    selected_filters = {}
    user_question = ''
    x_axis_options = []
    y_axis_options = []
    chart_type_options = ['Bar', 'Line', 'Pie', 'Histogram']
    selected_chart_type = request.form.get('chart_type', 'Bar')
    selected_x_axis = request.form.get('x_axis', '')
    selected_y_axis = request.form.get('y_axis', '')

    action = request.form.get('action', 'upload')
    uploaded_file = request.files.get('data_file')

    if request.method == 'POST' and uploaded_file and uploaded_file.filename:
        if not allowed_file(uploaded_file.filename):
            error = 'Unsupported file format. Please upload CSV, XLS, or XLSX.'
        else:
            try:
                df = load_dataframe(uploaded_file)
                if df.empty:
                    raise ValueError('The uploaded file is empty.')

                date_columns = detect_date_columns(df)
                numeric_columns = df.select_dtypes(include='number').columns.tolist()
                categorical_columns = df.select_dtypes(include=['object', 'category']).columns.tolist()
                categorical_options = build_categorical_options(df)

                DASHBOARD_STATE.update({
                    'original_df': df,
                    'categorical_columns': categorical_columns,
                    'date_columns': date_columns,
                    'numeric_columns': numeric_columns,
                    'categorical_options': categorical_options,
                })
                selected_filters = {col: 'All' for col in categorical_columns}
            except Exception as exc:
                error = f'Could not read the file. {str(exc)}'

    if DASHBOARD_STATE['original_df'] is not None:
        original_df = DASHBOARD_STATE['original_df']
        if request.method == 'POST' and uploaded_file and uploaded_file.filename:
            df = original_df.copy()
        else:
            df = original_df.copy()

        for col in DASHBOARD_STATE['categorical_columns']:
            selected_filters[col] = request.form.get(col, 'All')

        x_axis_options = list(dict.fromkeys(DASHBOARD_STATE['categorical_columns'] + DASHBOARD_STATE['date_columns']))
        y_axis_options = DASHBOARD_STATE['numeric_columns']
        if not selected_x_axis and x_axis_options:
            selected_x_axis = x_axis_options[0]
        if not selected_y_axis and y_axis_options:
            selected_y_axis = y_axis_options[0]

        filtered_df = apply_filters(df, selected_filters)
        preview_columns = filtered_df.columns.tolist()
        preview_rows = filtered_df.head(5).to_dict(orient='records')
        kpis = calculate_kpis(filtered_df)
        if action == 'generate_chart':
            bar_chart, pie_chart, histogram_chart, line_chart, chart_summary, trend_text = build_manual_chart(
                filtered_df,
                selected_x_axis,
                selected_y_axis,
                selected_chart_type,
            )
        else:
            bar_chart, pie_chart, histogram_chart, line_chart, chart_summary, trend_text = build_plotly_charts(
                filtered_df,
                DASHBOARD_STATE['date_columns'],
            )
        insights = generate_ai_insights(filtered_df, selected_filters)

        if action == 'ask':
            user_question = request.form.get('user_question', '').strip()
            ai_response = ask_data_question(filtered_df, selected_filters, user_question)
        elif action == 'export':
            pdf_buffer = create_pdf_report(kpis, insights, chart_summary, selected_filters)
            return send_file(
                pdf_buffer,
                as_attachment=True,
                download_name='dashboard_report.pdf',
                mimetype='application/pdf',
            )

    elif request.method == 'POST' and not uploaded_file:
        error = 'Please upload a dataset before applying filters or asking questions.'

    return render_template(
        'index.html',
        error=error,
        preview_columns=preview_columns,
        preview_rows=preview_rows,
        kpis=kpis,
        bar_chart=bar_chart,
        pie_chart=pie_chart,
        histogram_chart=histogram_chart,
        line_chart=line_chart,
        chart_summary=chart_summary,
        trend_text=trend_text,
        insights=insights,
        categorical_columns=DASHBOARD_STATE['categorical_columns'],
        categorical_options=DASHBOARD_STATE['categorical_options'],
        selected_filters=selected_filters,
        x_axis_options=x_axis_options,
        y_axis_options=y_axis_options,
        chart_type_options=chart_type_options,
        selected_chart_type=selected_chart_type,
        selected_x_axis=selected_x_axis,
        selected_y_axis=selected_y_axis,
        ai_response=ai_response,
        user_question=user_question,
    )


if __name__ == '__main__':
    app.run(debug=True)

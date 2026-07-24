from flask import Flask, render_template, request, redirect, url_for, session, flash, send_file
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from flask_bcrypt import Bcrypt
from flask_wtf import FlaskForm
from wtforms import StringField, PasswordField, SubmitField, IntegerField, FloatField, SelectField
from wtforms.validators import DataRequired, NumberRange
import pickle
import numpy as np
import plotly.express as px
import pandas as pd
import plotly.io as pio
import subprocess
import os
import shap
from datetime import datetime
import io

app = Flask(__name__)
app.secret_key = 'your_secret_key'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///ecommerce.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)
bcrypt = Bcrypt(app)
login_manager = LoginManager(app)
login_manager.login_view = 'home'

# --- Database Models ---
class User(db.Model, UserMixin):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(50), unique=True, nullable=False)
    password = db.Column(db.String(100), nullable=False)

class PredictionHistory(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    category = db.Column(db.String(100))
    region = db.Column(db.String(100))
    quantity = db.Column(db.Integer)
    predicted_sales = db.Column(db.Float)
    is_profitable = db.Column(db.String(50))
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# --- WTForms ---
class LoginForm(FlaskForm):
    username = StringField('Username', validators=[DataRequired()])
    password = PasswordField('Password', validators=[DataRequired()])
    submit = SubmitField('Login')

class PredictionForm(FlaskForm):
    category_name = SelectField('Category Name', validators=[DataRequired()])
    customer_region = SelectField('Customer Region', validators=[DataRequired()])
    shipping_type = SelectField('Shipping Type', validators=[DataRequired()])
    customer_segment = SelectField('Customer Segment', validators=[DataRequired()])
    order_quantity = IntegerField('Order Quantity', validators=[DataRequired(), NumberRange(min=1)])
    order_item_discount = FloatField('Discount Amount ($)', validators=[DataRequired(), NumberRange(min=0)])
    days_for_shipment_scheduled = IntegerField('Days for Shipment (Scheduled)', validators=[DataRequired(), NumberRange(min=0)])
    days_for_shipment_real = IntegerField('Days for Shipment (Actual)', validators=[DataRequired(), NumberRange(min=0)])
    submit = SubmitField('Get AI Insights')

# Load models and explainer
def load_resources():
    try:
        with open('models/sales_model222.pkl', 'rb') as f:
            sales_model = pickle.load(f)
        with open('models/profit_model222.pkl', 'rb') as f:
            profit_model = pickle.load(f)
        with open('models/label_encoders222.pkl', 'rb') as f:
            encoders = pickle.load(f)
        with open('models/shap_explainer.pkl', 'rb') as f:
            shap_explainer = pickle.load(f)
        
        prophet_model = None
        if os.path.exists('models/prophet_model.pkl'):
            with open('models/prophet_model.pkl', 'rb') as f:
                prophet_model = pickle.load(f)
                
        return sales_model, profit_model, encoders, shap_explainer, prophet_model
    except Exception as e:
        print(f"Error loading models: {e}")
        return None, None, None, None, None

sales_model, profit_model, encoders, shap_explainer, prophet_model = load_resources()

# Home Page (Login)
@app.route('/', methods=['GET', 'POST'])
def home():
    if current_user.is_authenticated:
        return redirect(url_for('predict'))
    form = LoginForm()
    if form.validate_on_submit():
        user = User.query.filter_by(username=form.username.data).first()
        if user and bcrypt.check_password_hash(user.password, form.password.data):
            login_user(user)
            return redirect(url_for('predict'))
        else:
            flash('Invalid username or password', 'error')
    return render_template('home.html', form=form)

# Prediction Page
@app.route('/predict', methods=['GET', 'POST'])
@login_required
def predict():
    form = PredictionForm()
    if encoders:
        form.category_name.choices = [(c, c) for c in encoders['category_name'].classes_]
        form.customer_region.choices = [(c, c) for c in encoders['customer_region'].classes_]
        form.shipping_type.choices = [(c, c) for c in encoders['shipping_type'].classes_]
        form.customer_segment.choices = [(c, c) for c in encoders['customer_segment'].classes_]

    predicted_sales = None
    profit_prediction = None
    explanation = None

    if form.validate_on_submit():
        try:
            category_name = form.category_name.data
            customer_region = form.customer_region.data
            shipping_type = form.shipping_type.data
            customer_segment = form.customer_segment.data
            order_quantity = form.order_quantity.data
            days_scheduled = form.days_for_shipment_scheduled.data
            days_real = form.days_for_shipment_real.data
            discount = form.order_item_discount.data
            
            shipping_eff = days_scheduled - days_real

            cat = encoders['category_name'].transform([category_name])[0]
            region = encoders['customer_region'].transform([customer_region])[0]
            shipping = encoders['shipping_type'].transform([shipping_type])[0]
            segment = encoders['customer_segment'].transform([customer_segment])[0]

            input_data = np.array([[cat, region, shipping, segment, order_quantity, days_scheduled, discount, shipping_eff]])

            predicted_sales = round(sales_model.predict(input_data)[0], 2)
            profit_class = profit_model.predict(input_data)[0]
            profit_prediction = "Profitable ✅" if profit_class == 1 else "Not Profitable ❌"
            
            # Store in History
            history = PredictionHistory(
                user_id=current_user.id,
                category=category_name,
                region=customer_region,
                quantity=order_quantity,
                predicted_sales=predicted_sales,
                is_profitable=profit_prediction
            )
            db.session.add(history)
            db.session.commit()

            shap_v = shap_explainer.shap_values(input_data)
            feature_names = ['Category', 'Region', 'Shipping Type', 'Segment', 'Quantity', 'Scheduled Days', 'Discount', 'Efficiency']
            importance = shap_v[0]
            explanation = sorted(zip(feature_names, importance), key=lambda x: abs(x[1]), reverse=True)
            flash("Prediction Successful!", "success")
        except Exception as e:
            flash(f"Error: {str(e)}", 'error')

    return render_template('predict.html',
                           form=form,
                           predicted_sales=predicted_sales,
                           profit_prediction=profit_prediction,
                           explanation=explanation,
                           encoders=encoders)

@app.route('/bulk-predict', methods=['GET', 'POST'])
@login_required
def bulk_predict():
    if request.method == 'POST':
        if 'file' not in request.files:
            flash("No file part", "error")
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            flash("No selected file", "error")
            return redirect(request.url)
        
        if file and (file.filename.endswith('.xlsx') or file.filename.endswith('.xls')):
            try:
                df = pd.read_excel(file)
                # Check for required columns
                req_cols = ['category_name', 'customer_region', 'shipping_type', 'customer_segment', 
                            'order_quantity', 'days_for_shipment_scheduled', 'days_for_shipment_real', 'order_item_discount']
                
                if not all(col in df.columns for col in req_cols):
                    flash(f"Missing columns. Required: {', '.join(req_cols)}", "error")
                    return redirect(request.url)

                # Process predictions
                processed_df = df.copy()
                preds = []
                profits = []
                
                for _, row in df.iterrows():
                    cat = encoders['category_name'].transform([row['category_name']])[0]
                    reg = encoders['customer_region'].transform([row['customer_region']])[0]
                    ship = encoders['shipping_type'].transform([row['shipping_type']])[0]
                    seg = encoders['customer_segment'].transform([row['customer_segment']])[0]
                    eff = row['days_for_shipment_scheduled'] - row['days_for_shipment_real']
                    
                    inp = np.array([[cat, reg, ship, seg, row['order_quantity'], row['days_for_shipment_scheduled'], row['order_item_discount'], eff]])
                    
                    preds.append(round(sales_model.predict(inp)[0], 2))
                    profits.append("Profitable" if profit_model.predict(inp)[0] == 1 else "Not Profitable")
                
                processed_df['Predicted_Sales'] = preds
                processed_df['Profitability_Status'] = profits
                
                # Create output stream
                output = io.BytesIO()
                with pd.ExcelWriter(output, engine='openpyxl') as writer:
                    processed_df.to_excel(writer, index=False)
                output.seek(0)
                
                flash("Bulk Prediction Complete!", "success")
                return send_file(output, as_attachment=True, download_name="Predictions_Output.xlsx")
            except Exception as e:
                flash(f"Processing Error: {str(e)}", "error")
    
    return render_template('dashboard.html', title="Bulk Prediction", show_bulk=True)

@app.route('/history')
@login_required
def history():
    user_history = PredictionHistory.query.filter_by(user_id=current_user.id).order_by(PredictionHistory.timestamp.desc()).all()
    return render_template('dashboard.html', history=user_history, title="Prediction History")

@app.route('/visual', methods=['GET', 'POST'])
@login_required
def chart():
    df = pd.read_csv("Ecommerce_data.csv", encoding='latin-1')
    
    selected_region = request.form.get('region', 'All')
    selected_category = request.form.get('category', 'All')
    chart_type = request.form.get('chart_type', 'Bar')

    filtered_df = df.copy()
    if selected_region != "All":
        filtered_df = filtered_df[filtered_df["customer_region"] == selected_region]
    if selected_category != "All":
        filtered_df = filtered_df[filtered_df["category_name"] == selected_category]

    fig = None
    if chart_type == 'Bar':
        bar_data = filtered_df.groupby("category_name")["sales_per_order"].sum().reset_index()
        fig = px.bar(bar_data, x="category_name", y="sales_per_order", color="category_name", title="Sales by Category")
    elif chart_type == 'Pie':
        pie_data = filtered_df.groupby("customer_segment")["sales_per_order"].sum().reset_index()
        fig = px.pie(pie_data, names="customer_segment", values="sales_per_order", title="Sales by Segment")
    elif chart_type == 'Heatmap':
        heat_data = filtered_df.groupby(["customer_region", "category_name"])["sales_per_order"].sum().reset_index()
        fig = px.density_heatmap(heat_data, x="customer_region", y="category_name", z="sales_per_order", title="Region vs Category Sales Heatmap")
    elif chart_type == 'Line':
        filtered_df['order_date'] = pd.to_datetime(filtered_df['order_date'], dayfirst=True)
        line_data = filtered_df.groupby('order_date')['sales_per_order'].sum().reset_index()
        fig = px.line(line_data, x='order_date', y='sales_per_order', title='Sales Trend Over Time')

    graph_html = pio.to_html(fig, full_html=False) if fig else ""

    regions = ["All"] + sorted(df["customer_region"].dropna().unique().tolist())
    categories = ["All"] + sorted(df["category_name"].dropna().unique().tolist())

    return render_template("chart_filter.html", chart=graph_html, regions=regions, categories=categories,
                           selected_region=selected_region, selected_category=selected_category, selected_chart=chart_type)

@app.route('/forecast')
@login_required
def forecast():
    global prophet_model
    if prophet_model is None:
        flash("Forecasting model not found. Retrain models first.", "error")
        return redirect(url_for('predict'))

    future = prophet_model.make_future_dataframe(periods=12, freq='M')
    forecast_df = prophet_model.predict(future)

    fig = px.line(forecast_df, x='ds', y='yhat', title='12-Month Sales Forecast')
    fig.add_scatter(x=forecast_df['ds'], y=forecast_df['yhat_lower'], fill='tonexty', mode='none', name='Lower Bound')
    fig.add_scatter(x=forecast_df['ds'], y=forecast_df['yhat_upper'], fill='tonexty', mode='none', name='Upper Bound')
    
    graph_html = pio.to_html(fig, full_html=False)
    return render_template('dashboard.html', chart=graph_html, title="AI Sales Forecasting")

@app.route('/retrain', methods=['GET', 'POST'])
@login_required
def retrain():
    message = None
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file part', 'error')
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            flash('No selected file', 'error')
            return redirect(request.url)
        
        if file:
            file.save('Ecommerce_data.csv')
            try:
                result = subprocess.run(['python', 'test.py'], capture_output=True, text=True)
                if result.returncode == 0:
                    global sales_model, profit_model, encoders, shap_explainer, prophet_model
                    sales_model, profit_model, encoders, shap_explainer, prophet_model = load_resources()
                    flash("✅ Models retrained successfully!", "success")
                else:
                    flash(f"❌ Training failed: {result.stderr}", "error")
            except Exception as e:
                flash(f"❌ Error: {e}", "error")
                
    return render_template('dashboard.html', title="Retrain Models", show_retrain=True)

# Power BI paths
POWER_BI_PATH = r"C:\Program Files\Microsoft Power BI Desktop\bin\PBIDesktop.exe"
PBIX_FILE = "Ecommerce.pbix"

@app.route('/open-powerbi')
@login_required
def open_powerbi():
    try:
        if os.path.exists(POWER_BI_PATH):
            subprocess.Popen([POWER_BI_PATH, PBIX_FILE])
            return render_template('dashboard.html', message="✅ Power BI Dashboard is opening!", title="Power BI")
        else:
            flash(f"Power BI Desktop not found at {POWER_BI_PATH}", "error")
            return redirect(url_for('predict'))
    except Exception as e:
        flash(f"Error opening Power BI: {e}", "error")
        return redirect(url_for('predict'))

# Logout
@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('home'))

# --- DB Initialization ---
def init_db():
    with app.app_context():
        db.create_all()
        if not User.query.filter_by(username='admin').first():
            hashed_pw = bcrypt.generate_password_hash('admin').decode('utf-8')
            admin = User(username='admin', password=hashed_pw)
            db.session.add(admin)
            db.session.commit()

import io
from fpdf import FPDF

# ... (previous imports)

@app.route('/export-report', methods=['GET'])
@login_required
def export_report():
    region = request.args.get('region', 'All')
    category = request.args.get('category', 'All')
    export_format = request.args.get('format', 'excel')
    
    df = pd.read_csv("Ecommerce_data.csv", encoding='latin-1')
    
    # Apply filters
    filtered_df = df.copy()
    if region != "All":
        filtered_df = filtered_df[filtered_df["customer_region"] == region]
    if category != "All":
        filtered_df = filtered_df[filtered_df["category_name"] == category]
        
    if export_format == 'excel':
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            filtered_df.to_excel(writer, index=False, sheet_name='Filtered Data')
        output.seek(0)
        return send_file(output, as_attachment=True, download_name=f"Sales_Report_{region}_{category}.xlsx")
    
    elif export_format == 'pdf':
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Arial", 'B', 16)
        pdf.cell(200, 10, txt="E-commerce Sales Analysis Report", ln=True, align='C')
        pdf.set_font("Arial", size=12)
        pdf.cell(200, 10, txt=f"Filters: Region={region}, Category={category}", ln=True, align='L')
        pdf.cell(200, 10, txt=f"Total Records: {len(filtered_df)}", ln=True, align='L')
        pdf.cell(200, 10, txt=f"Total Sales: ${filtered_df['sales_per_order'].sum():.2f}", ln=True, align='L')
        
        pdf.ln(10)
        pdf.set_font("Arial", 'B', 12)
        pdf.cell(100, 10, "Top 10 Rows (Sample Data)", ln=True)
        pdf.set_font("Arial", size=10)
        
        # Add simple table headers
        pdf.cell(40, 10, "Order ID", border=1)
        pdf.cell(60, 10, "Category", border=1)
        pdf.cell(40, 10, "Region", border=1)
        pdf.cell(30, 10, "Sales", border=1)
        pdf.ln()
        
        # Add sample data
        for _, row in filtered_df.head(10).iterrows():
            pdf.cell(40, 10, str(row['order_id']), border=1)
            pdf.cell(60, 10, str(row['category_name'])[:25], border=1)
            pdf.cell(40, 10, str(row['customer_region']), border=1)
            pdf.cell(30, 10, f"${row['sales_per_order']:.2f}", border=1)
            pdf.ln()
            
        pdf_output = io.BytesIO()
        pdf_str = pdf.output(dest='S')
        pdf_output.write(pdf_str)
        pdf_output.seek(0)
        return send_file(pdf_output, as_attachment=True, download_name=f"Report_{region}_{category}.pdf", mimetype='application/pdf')

if __name__ == "__main__":
    init_db()
    app.run(debug=True)

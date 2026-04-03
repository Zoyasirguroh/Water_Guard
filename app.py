"""
WaterGuard — Potable Water Quality Predictor
Flask Application with all modules:
  1. Home Page
  2. About Page
  3. Data Entry Page (Water Quality Input Form)
  4. Prediction Result Page
  5. Risk Analysis & Visualization Page
  6. Certificate Download Page
  7. User Login and Registration
  8. Admin Dashboard
"""

from flask import (
    Flask, render_template, request, redirect, url_for,
    session, flash, jsonify, send_file
)
from functools import wraps
import pickle
import numpy as np
import os
import json
import hashlib
import uuid
from datetime import datetime

# PDF generation
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import inch, mm
from reportlab.pdfgen import canvas
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Table, TableStyle

app = Flask(__name__)
app.secret_key = 'waterguard-secret-key-2025'

# ─── Load ML Model ───────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'xgb_water_model.pkl')
FEATURES_PATH = os.path.join(os.path.dirname(__file__), 'models', 'feature_names.pkl')

with open(MODEL_PATH, 'rb') as f:
    model = pickle.load(f)
with open(FEATURES_PATH, 'rb') as f:
    feature_names = pickle.load(f)

# ─── WHO Thresholds ──────────────────────────────────────────
WHO_THRESHOLDS = {
    'ph':              {'min': 6.5, 'max': 8.5,  'unit': '',       'label': 'pH Level'},
    'Hardness':        {'min': 0,   'max': 300,  'unit': 'mg/L',   'label': 'Hardness'},
    'Solids':          {'min': 0,   'max': 30000,'unit': 'mg/L',   'label': 'Total Dissolved Solids'},
    'Chloramines':     {'min': 0,   'max': 7,    'unit': 'mg/L',   'label': 'Chloramines'},
    'Sulfate':         {'min': 0,   'max': 350,  'unit': 'mg/L',   'label': 'Sulfate'},
    'Conductivity':    {'min': 0,   'max': 500,  'unit': 'μS/cm',  'label': 'Conductivity'},
    'Organic_carbon':  {'min': 0,   'max': 15,   'unit': 'mg/L',   'label': 'Organic Carbon'},
    'Trihalomethanes': {'min': 0,   'max': 80,   'unit': 'μg/L',   'label': 'Trihalomethanes'},
    'Turbidity':       {'min': 0,   'max': 4,    'unit': 'NTU',    'label': 'Turbidity'},
}

# ─── In-Memory Data Stores ───────────────────────────────────
users_db = {
    'admin': {
        'password': hashlib.sha256('admin123'.encode()).hexdigest(),
        'name': 'Administrator',
        'role': 'admin',
        'created': datetime.now().isoformat()
    }
}

predictions_db = []  # All predictions history
user_predictions = {}  # Per-user predictions


# ─── Auth Helpers ─────────────────────────────────────────────
def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user' not in session:
            flash('Please login to access this page.', 'warning')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated

def admin_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user' not in session:
            flash('Please login to access this page.', 'warning')
            return redirect(url_for('login'))
        if users_db.get(session['user'], {}).get('role') != 'admin':
            flash('Admin access required.', 'danger')
            return redirect(url_for('home'))
        return f(*args, **kwargs)
    return decorated


# ═══════════════════════════════════════════════════════════════
# MODULE 1: HOME PAGE
# ═══════════════════════════════════════════════════════════════
@app.route('/')
def home():
    stats = {
        'total_tests': len(predictions_db),
        'potable': sum(1 for p in predictions_db if p['result'] == 'Potable'),
        'hazardous': sum(1 for p in predictions_db if p['result'] == 'Hazardous'),
        'users': len(users_db)
    }
    return render_template('home.html', stats=stats)


# ═══════════════════════════════════════════════════════════════
# MODULE 2: ABOUT PAGE
# ═══════════════════════════════════════════════════════════════
@app.route('/about')
def about():
    return render_template('about.html')


# ═══════════════════════════════════════════════════════════════
# MODULE 3: DATA ENTRY PAGE
# ═══════════════════════════════════════════════════════════════
@app.route('/predict', methods=['GET'])
@login_required
def predict_form():
    return render_template('predict_form.html', thresholds=WHO_THRESHOLDS)


# ═══════════════════════════════════════════════════════════════
# MODULE 4: PREDICTION RESULT PAGE
# ═══════════════════════════════════════════════════════════════
@app.route('/predict', methods=['POST'])
@login_required
def predict():
    try:
        # Collect input values
        input_data = {}
        for feat in feature_names:
            val = request.form.get(feat)
            if val is None or val.strip() == '':
                flash(f'Please enter a value for {WHO_THRESHOLDS[feat]["label"]}.', 'danger')
                return redirect(url_for('predict_form'))
            input_data[feat] = float(val)

        # Prepare for prediction
        X_input = np.array([[input_data[f] for f in feature_names]])

        # Get prediction and probability
        prediction = model.predict(X_input)[0]
        proba = model.predict_proba(X_input)[0]
        confidence = float(max(proba)) * 100
        result = 'Potable' if prediction == 1 else 'Hazardous'

        # Risk analysis: check each parameter against WHO thresholds
        risk_factors = []
        for feat in feature_names:
            val = input_data[feat]
            thresh = WHO_THRESHOLDS[feat]
            status = 'safe'
            if feat == 'ph':
                if val < thresh['min'] or val > thresh['max']:
                    status = 'danger'
                elif abs(val - 7.0) > 1.2:
                    status = 'warning'
            else:
                if val > thresh['max']:
                    status = 'danger'
                elif val > thresh['max'] * 0.85:
                    status = 'warning'

            risk_factors.append({
                'name': feat,
                'label': thresh['label'],
                'value': round(val, 2),
                'unit': thresh['unit'],
                'threshold_min': thresh['min'],
                'threshold_max': thresh['max'],
                'status': status,
            })

        # Feature importance from the model
        importances = model.feature_importances_
        feature_importance = []
        for i, feat in enumerate(feature_names):
            feature_importance.append({
                'name': feat,
                'label': WHO_THRESHOLDS[feat]['label'],
                'importance': round(float(importances[i]) * 100, 2)
            })
        feature_importance.sort(key=lambda x: x['importance'], reverse=True)

        # Generate risk summary
        danger_params = [r for r in risk_factors if r['status'] == 'danger']
        warning_params = [r for r in risk_factors if r['status'] == 'warning']

        if result == 'Potable':
            if warning_params:
                risk_summary = f"Water is safe to drink, but {len(warning_params)} parameter(s) are approaching threshold limits. Monitor {', '.join([p['label'] for p in warning_params])}."
            else:
                risk_summary = "All parameters are within safe WHO-recommended limits. Water is safe for consumption."
        else:
            risk_summary = f"Water is NOT safe for drinking. {len(danger_params)} parameter(s) exceed WHO limits: {', '.join([p['label'] for p in danger_params])}."
            if warning_params:
                risk_summary += f" Additionally, {len(warning_params)} parameter(s) are near threshold."

        # Store prediction
        pred_record = {
            'id': str(uuid.uuid4())[:8],
            'user': session['user'],
            'timestamp': datetime.now().isoformat(),
            'input_data': input_data,
            'result': result,
            'confidence': round(confidence, 1),
            'risk_factors': risk_factors,
            'risk_summary': risk_summary,
        }
        predictions_db.append(pred_record)
        if session['user'] not in user_predictions:
            user_predictions[session['user']] = []
        user_predictions[session['user']].append(pred_record)

        # Store in session for certificate
        session['last_prediction'] = pred_record

        return render_template('result.html',
            result=result,
            confidence=round(confidence, 1),
            risk_factors=risk_factors,
            risk_summary=risk_summary,
            feature_importance=feature_importance,
            input_data=input_data,
            pred_id=pred_record['id']
        )

    except Exception as e:
        flash(f'Error processing prediction: {str(e)}', 'danger')
        return redirect(url_for('predict_form'))


# ═══════════════════════════════════════════════════════════════
# MODULE 5: RISK ANALYSIS & VISUALIZATION PAGE
# ═══════════════════════════════════════════════════════════════
@app.route('/trends')
@login_required
def trends():
    user_preds = user_predictions.get(session['user'], [])
    return render_template('trends.html', predictions=user_preds)

@app.route('/api/trend-data')
@login_required
def trend_data():
    user_preds = user_predictions.get(session['user'], [])
    chart_data = []
    for p in user_preds:
        chart_data.append({
            'timestamp': p['timestamp'],
            'result': p['result'],
            'confidence': p['confidence'],
            'ph': p['input_data'].get('ph', 0),
            'Turbidity': p['input_data'].get('Turbidity', 0),
            'Solids': p['input_data'].get('Solids', 0),
        })
    return jsonify(chart_data)


# ═══════════════════════════════════════════════════════════════
# MODULE 6: CERTIFICATE DOWNLOAD PAGE
# ═══════════════════════════════════════════════════════════════
@app.route('/certificate/<pred_id>')
@login_required
def certificate(pred_id):
    # Find prediction
    pred = None
    for p in predictions_db:
        if p['id'] == pred_id:
            pred = p
            break

    if not pred:
        flash('Prediction not found.', 'danger')
        return redirect(url_for('home'))

    if pred['result'] != 'Potable':
        flash('Certificates are only generated for potable water samples.', 'warning')
        return redirect(url_for('trends'))

    return render_template('certificate.html', prediction=pred)


@app.route('/download-certificate/<pred_id>')
@login_required
def download_certificate(pred_id):
    pred = None
    for p in predictions_db:
        if p['id'] == pred_id:
            pred = p
            break

    if not pred or pred['result'] != 'Potable':
        flash('Certificate not available.', 'danger')
        return redirect(url_for('home'))

    # Generate PDF
    filepath = f'/tmp/waterguard_certificate_{pred_id}.pdf'
    _generate_certificate_pdf(filepath, pred)
    return send_file(filepath, as_attachment=True, download_name=f'WaterGuard_Certificate_{pred_id}.pdf')


def _generate_certificate_pdf(filepath, pred):
    """Generate a professional PDF safety certificate."""
    c = canvas.Canvas(filepath, pagesize=A4)
    width, height = A4

    # Background border
    c.setStrokeColor(colors.HexColor('#0a6e5c'))
    c.setLineWidth(3)
    c.rect(30, 30, width - 60, height - 60)
    c.setLineWidth(1)
    c.rect(35, 35, width - 70, height - 70)

    # Header
    c.setFillColor(colors.HexColor('#0a6e5c'))
    c.setFont('Helvetica-Bold', 28)
    c.drawCentredString(width / 2, height - 90, 'WATERGUARD')

    c.setFillColor(colors.HexColor('#333333'))
    c.setFont('Helvetica', 14)
    c.drawCentredString(width / 2, height - 115, 'Water Quality Safety Certificate')

    # Line
    c.setStrokeColor(colors.HexColor('#0a6e5c'))
    c.setLineWidth(2)
    c.line(80, height - 130, width - 80, height - 130)

    # Certificate body
    c.setFont('Helvetica', 12)
    c.setFillColor(colors.HexColor('#333333'))
    y = height - 170

    c.drawCentredString(width / 2, y, 'This is to certify that the water sample tested on')
    y -= 25
    c.setFont('Helvetica-Bold', 13)
    ts = pred['timestamp'][:19].replace('T', ' at ')
    c.drawCentredString(width / 2, y, ts)
    y -= 25
    c.setFont('Helvetica', 12)
    c.drawCentredString(width / 2, y, 'has been analyzed using the WaterGuard ML Prediction System')
    y -= 25
    c.drawCentredString(width / 2, y, 'and has been determined to be:')

    y -= 45
    c.setFont('Helvetica-Bold', 26)
    c.setFillColor(colors.HexColor('#0a6e5c'))
    c.drawCentredString(width / 2, y, 'POTABLE — SAFE FOR DRINKING')

    y -= 30
    c.setFont('Helvetica', 12)
    c.setFillColor(colors.HexColor('#555'))
    c.drawCentredString(width / 2, y, f'Confidence Score: {pred["confidence"]}%')

    # Parameters table
    y -= 45
    c.setFont('Helvetica-Bold', 13)
    c.setFillColor(colors.HexColor('#333'))
    c.drawCentredString(width / 2, y, 'Test Parameters')
    y -= 10

    table_data = [['Parameter', 'Value', 'WHO Limit', 'Status']]
    for rf in pred['risk_factors']:
        status_text = 'SAFE' if rf['status'] == 'safe' else ('WARNING' if rf['status'] == 'warning' else 'EXCEEDS')
        max_display = f"{rf['threshold_max']} {rf['unit']}"
        if rf['name'] == 'ph':
            max_display = f"{rf['threshold_min']} - {rf['threshold_max']}"
        table_data.append([
            rf['label'],
            f"{rf['value']} {rf['unit']}",
            max_display,
            status_text
        ])

    table = Table(table_data, colWidths=[150, 100, 100, 80])
    table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#0a6e5c')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 10),
        ('FONTSIZE', (0, 1), (-1, -1), 9),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 8),
        ('TOPPADDING', (0, 1), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 1), (-1, -1), 4),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#cccccc')),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f5f5f5')]),
    ]))

    tw, th = table.wrap(0, 0)
    table.drawOn(c, (width - tw) / 2, y - th)

    y = y - th - 40

    # Certificate ID and footer
    c.setFont('Helvetica', 9)
    c.setFillColor(colors.HexColor('#888'))
    c.drawCentredString(width / 2, y, f'Certificate ID: WG-{pred["id"].upper()}')
    y -= 15
    c.drawCentredString(width / 2, y, f'Tested by: {pred["user"]}')
    y -= 15
    c.drawCentredString(width / 2, y, 'Powered by WaterGuard ML System | XGBoost Classifier')

    # Decorative footer line
    c.setStrokeColor(colors.HexColor('#0a6e5c'))
    c.line(80, 60, width - 80, 60)
    c.setFont('Helvetica', 8)
    c.setFillColor(colors.HexColor('#aaa'))
    c.drawCentredString(width / 2, 47, 'This certificate is auto-generated. For official testing, consult a certified water laboratory.')

    c.save()


# ═══════════════════════════════════════════════════════════════
# MODULE 7: LOGIN & REGISTRATION
# ═══════════════════════════════════════════════════════════════
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')

        if username in users_db:
            hashed = hashlib.sha256(password.encode()).hexdigest()
            if users_db[username]['password'] == hashed:
                session['user'] = username
                session['name'] = users_db[username]['name']
                session['role'] = users_db[username]['role']
                flash(f'Welcome back, {users_db[username]["name"]}!', 'success')
                return redirect(url_for('home'))
        flash('Invalid username or password.', 'danger')
    return render_template('login.html')


@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        name = request.form.get('name', '').strip()
        password = request.form.get('password', '')
        confirm = request.form.get('confirm_password', '')

        if not username or not name or not password:
            flash('All fields are required.', 'danger')
        elif username in users_db:
            flash('Username already exists.', 'danger')
        elif password != confirm:
            flash('Passwords do not match.', 'danger')
        elif len(password) < 4:
            flash('Password must be at least 4 characters.', 'danger')
        else:
            users_db[username] = {
                'password': hashlib.sha256(password.encode()).hexdigest(),
                'name': name,
                'role': 'user',
                'created': datetime.now().isoformat()
            }
            session['user'] = username
            session['name'] = name
            session['role'] = 'user'
            flash(f'Account created! Welcome, {name}.', 'success')
            return redirect(url_for('home'))
    return render_template('register.html')


@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out.', 'info')
    return redirect(url_for('home'))


# ═══════════════════════════════════════════════════════════════
# MODULE 8: ADMIN DASHBOARD
# ═══════════════════════════════════════════════════════════════
@app.route('/admin')
@admin_required
def admin_dashboard():
    stats = {
        'total_tests': len(predictions_db),
        'potable': sum(1 for p in predictions_db if p['result'] == 'Potable'),
        'hazardous': sum(1 for p in predictions_db if p['result'] == 'Hazardous'),
        'total_users': len(users_db),
        'recent_predictions': predictions_db[-20:][::-1],
        'users': [
            {'username': u, 'name': d['name'], 'role': d['role'], 'created': d['created'],
             'tests': len(user_predictions.get(u, []))}
            for u, d in users_db.items()
        ]
    }
    return render_template('admin.html', stats=stats)

@app.route('/api/admin/stats')
@admin_required
def admin_stats_api():
    daily = {}
    for p in predictions_db:
        day = p['timestamp'][:10]
        if day not in daily:
            daily[day] = {'potable': 0, 'hazardous': 0}
        if p['result'] == 'Potable':
            daily[day]['potable'] += 1
        else:
            daily[day]['hazardous'] += 1
    return jsonify(daily)


# ═══════════════════════════════════════════════════════════════
# RUN APP
# ═══════════════════════════════════════════════════════════════
if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)

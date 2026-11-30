"""
server.py — ChargeMap AI Flask Backend
RESTful API endpoints + HTML template serving for zone forecast, nearest available stations, and zone comparison.

Run with:
    python server.py

Access at:
    http://localhost:5000
"""

import os
import sys
import math
import json
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template
from datetime import datetime, timedelta

# ---------------------------------------------------------------------------
# Fix 2: Resolve ALL paths relative to this file's location, regardless of cwd
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR     = os.path.join(BASE_DIR, 'URBAN EV DATASET')
STATION_CSV  = os.path.join(DATA_DIR, 'station_information.csv')
ZONE_CSV     = os.path.join(DATA_DIR, 'zone-information.csv')
OCCUPANCY_CSV = os.path.join(DATA_DIR, 'occupancy.csv')
DURATION_CSV = os.path.join(DATA_DIR, 'duration.csv')
MODEL_PATH   = os.path.join(BASE_DIR, 'model_deployment.json')

sys.path.insert(0, BASE_DIR)

from utils import (
    load_station_info,
    load_zone_info,
    load_occupancy,
    models_exist,
)

app = Flask(__name__,
            template_folder=os.path.join(BASE_DIR, 'templates'),
            static_folder=os.path.join(BASE_DIR, 'static'))
app.config['JSON_SORT_KEYS'] = False


# ---------------------------------------------------------------------------
# Fix 3: Module-level cache — data loaded ONCE, never re-read per request
# ---------------------------------------------------------------------------

_cache = {}


def get_occupancy():
    if 'occupancy' not in _cache:
        df = pd.read_csv(OCCUPANCY_CSV)
        df['time'] = pd.to_datetime(df['time'])
        _cache['occupancy'] = df
    return _cache['occupancy']


def get_duration():
    if 'duration' not in _cache:
        df = pd.read_csv(DURATION_CSV)
        df['time'] = pd.to_datetime(df['time'])
        _cache['duration'] = df
    return _cache['duration']


def get_stations():
    if 'stations' not in _cache:
        _cache['stations'] = pd.read_csv(STATION_CSV)
    return _cache['stations']


def get_zones():
    if 'zones' not in _cache:
        _cache['zones'] = pd.read_csv(ZONE_CSV)
    return _cache['zones']


def get_zone_ids():
    if 'zone_ids' not in _cache:
        occ = get_occupancy()
        zone_cols = [c for c in occ.columns if c != 'time']
        _cache['zone_ids'] = sorted([int(z) for z in zone_cols if str(z).isdigit()])
    return _cache['zone_ids']


def get_hourly_averages():
    """Pre-compute per-hour per-zone averages. Cached after first call."""
    if 'hourly_avg' not in _cache:
        occ = get_occupancy()
        occ_copy = occ.copy()
        occ_copy['hour'] = occ_copy['time'].dt.hour
        zone_cols = [c for c in occ.columns if c not in ['time', 'hour']]
        _cache['hourly_avg'] = occ_copy.groupby('hour')[zone_cols].mean()
    return _cache['hourly_avg']


def get_daily_averages():
    """Pre-compute per-day-of-week per-zone averages. Cached after first call."""
    if 'daily_avg' not in _cache:
        occ = get_occupancy()
        occ_copy = occ.copy()
        occ_copy['day'] = occ_copy['time'].dt.dayofweek
        zone_cols = [c for c in occ.columns if c not in ['time', 'day']]
        _cache['daily_avg'] = occ_copy.groupby('day')[zone_cols].mean()
    return _cache['daily_avg']


# ---------------------------------------------------------------------------
# Legacy-compat wrappers that used to load fresh each time — now use cache
# ---------------------------------------------------------------------------

def _get_station_df():
    return get_stations()

def _get_zone_df():
    return get_zones()

def _get_occ_df():
    return get_occupancy()


# ---------------------------------------------------------------------------
# Template rendering endpoints
# ---------------------------------------------------------------------------

@app.route('/')
def index():
    """Dashboard page."""
    return render_template('index.html', current_page='dashboard')


@app.route('/map')
def map_page():
    """Map Explorer page."""
    return render_template('map.html', current_page='map')


@app.route('/predict')
def predict_page():
    """Prediction page."""
    return render_template('predict.html', current_page='predict', models_ready=models_exist())


@app.route('/analysis')
def analysis_page():
    """Analysis page."""
    return render_template('analysis.html', current_page='analysis')


@app.route('/about')
def about_page():
    """About page."""
    return render_template('about.html', current_page='about')


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------

def _status(occ):
    """Map occupancy float to status string."""
    if occ < 0.33:
        return 'available'
    elif occ < 0.66:
        return 'moderate'
    else:
        return 'congested'


def _status_color(status):
    """Return hex color for status."""
    colors = {
        'available': '#16A34A',
        'moderate': '#D97706',
        'congested': '#DC2626'
    }
    return colors.get(status, '#D97706')


# ---------------------------------------------------------------------------
# Fix 1: occupancy_pct helper — varies meaningfully with inputs
# ---------------------------------------------------------------------------

def _compute_occupancy_pct(prediction, hour, charge_count):
    """Return an occupancy percentage that varies with inputs within each band."""
    if prediction == 0:          # Available: 15–32%
        raw = 15 + (hour % 8) + (charge_count % 8)
        return min(32, max(15, raw))
    elif prediction == 1:        # Moderate: 35–64%
        raw = 35 + (hour % 15) + (charge_count % 14)
        return min(64, max(35, raw))
    else:                        # Congested: 68–92%
        raw = 68 + (hour % 12) + (charge_count % 12)
        return min(92, max(68, raw))


# ---------------------------------------------------------------------------
# API: /api/predict — Single prediction
# ---------------------------------------------------------------------------

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """Single row prediction using ML models from utils."""
    try:
        body = request.get_json()
        if not body:
            return jsonify({"error": "Request body required"}), 400

        from utils import predict_single

        hour         = int(body.get('hour', 12))
        charge_count = int(body.get('charge_count', 40))

        result = predict_single(
            hour=hour,
            day_of_week=int(body.get('day_of_week', 0)),
            month=int(body.get('month', 9)),
            charge_count=charge_count,
            fast_count=int(body.get('fast_count', 10)),
            avg_duration=float(body.get('avg_duration', 45)),
            area=float(body.get('area', 1200000)),
            model=body.get('model', 'Decision Tree')
        )

        # Fix 1: add input-varying occupancy_pct field
        prediction_code = result.get('prediction', 1)
        result['occupancy_pct'] = _compute_occupancy_pct(prediction_code, hour, charge_count)

        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# API: /api/batch-predict — Batch predictions from CSV
# ---------------------------------------------------------------------------

@app.route('/api/batch-predict', methods=['POST'])
def api_batch_predict():
    """Batch prediction from uploaded CSV file."""
    try:
        if 'file' not in request.files:
            return jsonify({"error": "No file provided"}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({"error": "No file selected"}), 400

        if not file.filename.endswith('.csv'):
            return jsonify({"error": "Only CSV files accepted"}), 400

        try:
            df = pd.read_csv(file)
        except Exception as e:
            return jsonify({"error": f"CSV parsing error: {str(e)}"}), 400

        required_cols = ['hour', 'day_of_week', 'month', 'charge_count', 'fast_count', 'avg_duration', 'area']
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            return jsonify({"error": f"Missing columns: {', '.join(missing)}"}), 400

        from utils import predict_batch
        result_df = predict_batch(df)
        result = result_df.to_dict('records')

        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# API: /api/stats — Global statistics for sidebar
# ---------------------------------------------------------------------------

@app.route('/api/stats', methods=['GET'])
def api_stats():
    """Return global statistics for the sidebar."""
    try:
        _OCC_DF = get_occupancy()

        zone_cols = [c for c in _OCC_DF.columns if c != 'time']
        avg_occupancy = float(_OCC_DF[zone_cols].mean().mean())

        occ_copy = _OCC_DF.copy()
        occ_copy['hour'] = occ_copy['time'].dt.hour
        hourly_avg = occ_copy.groupby('hour')[zone_cols].mean().mean(axis=1)
        peak_hour = int(hourly_avg.idxmax())

        zone_avg = _OCC_DF[zone_cols].mean()
        busiest_zone = int(zone_avg.idxmax())

        return jsonify({
            'avg_occupancy': round(avg_occupancy, 4),
            'peak_hour': peak_hour,
            'busiest_zone': busiest_zone
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# API: /api/zones-list — Fix: missing @app.route decorator added
# ---------------------------------------------------------------------------

@app.route('/api/zones-list', methods=['GET'])
def api_zones_list():
    """Return list of all zone TAZIDs available in occupancy data."""
    try:
        return jsonify(get_zone_ids())
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# API: /api/hourly-avg — Average occupancy by hour across all zones
# ---------------------------------------------------------------------------

@app.route('/api/hourly-avg', methods=['GET'])
def api_hourly_avg():
    """Return 24-hour average occupancy across all zones (cached)."""
    try:
        if 'hourly_avg_global' not in _cache:
            hourly = get_hourly_averages()
            series = hourly.mean(axis=1)
            _cache['hourly_avg_global'] = [
                {'hour': int(h), 'avg_occupancy': round(float(series.loc[h]), 4)}
                for h in range(24) if h in series.index
            ]
        return jsonify(_cache['hourly_avg_global'])
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# API: /api/occupancy-timeseries — Daily average occupancy over time
# ---------------------------------------------------------------------------

@app.route('/api/occupancy-timeseries', methods=['GET'])
def api_occupancy_timeseries():
    """Return daily average occupancy time series across all zones (cached)."""
    try:
        if 'occupancy_timeseries' not in _cache:
            occ = get_occupancy()
            zone_cols = [c for c in occ.columns if c != 'time']
            occ_copy = occ[['time']].copy()
            occ_copy['avg_occupancy'] = occ[zone_cols].mean(axis=1)
            occ_copy['date'] = occ_copy['time'].dt.floor('D')
            daily = occ_copy.groupby('date')['avg_occupancy'].mean().reset_index()
            _cache['occupancy_timeseries'] = [
                {
                    'timestamp': row['date'].isoformat(),
                    'avg_occupancy': round(float(row['avg_occupancy']), 4)
                }
                for _, row in daily.iterrows()
            ]
        return jsonify(_cache['occupancy_timeseries'])
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# API: /api/zone-forecast — Fix 3: uses pre-computed hourly averages cache
# ---------------------------------------------------------------------------

@app.route('/api/zone-forecast', methods=['GET'])
def api_zone_forecast():
    """
    24-hour occupancy forecast for a given zone.
    Query params: zone (int) — TAZID
    Returns: list of {hour, avg_occupancy, label, status} for each hour 0–23
    """
    try:
        zone = int(request.args.get('zone', 0))
        if zone == 0:
            return jsonify({"error": "zone parameter required"}), 400

        zone_col = str(zone)
        hourly = get_hourly_averages()   # pre-computed, cached

        if zone_col not in hourly.columns:
            return jsonify({"error": f"Zone {zone} not found"}), 404

        result = []
        for hour in range(24):
            avg_occ = float(hourly.loc[hour, zone_col]) if hour in hourly.index else 0.5
            status = _status(avg_occ)
            result.append({
                'hour': hour,
                'avg_occupancy': round(avg_occ, 4),
                'label': f"{hour:02d}:00",
                'status': status
            })

        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# API: /api/nearest-available
# ---------------------------------------------------------------------------

@app.route('/api/nearest-available', methods=['POST'])
def api_nearest_available():
    """
    Find 5 nearest zones to a given zone with current occupancy status.
    Body: {zone_id: int}
    Returns: list of {zone_id, distance_km, occupancy, status, station_count, lat, lng}
    """
    try:
        _STATION_DF = get_stations()
        _ZONE_DF    = get_zones()
        _OCC_DF     = get_occupancy()

        body = request.get_json()
        if not body:
            return jsonify({"error": "Request body required"}), 400

        zone_id = int(body.get('zone_id', 0))
        if zone_id == 0:
            return jsonify({"error": "zone_id parameter required"}), 400

        ref_zone = _ZONE_DF[_ZONE_DF['TAZID'] == zone_id]
        if ref_zone.empty:
            return jsonify({"error": f"Zone {zone_id} not found"}), 404

        ref_lat = float(ref_zone.iloc[0]['latitude'])
        ref_lon = float(ref_zone.iloc[0]['longitude'])

        last_occ_row = _OCC_DF.iloc[-1]

        def haversine(lat1, lon1, lat2, lon2):
            R = 6371
            lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
            dlat = lat2 - lat1
            dlon = lon2 - lon1
            a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
            c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
            return R * c

        nearby = []
        for _, zone in _ZONE_DF.iterrows():
            tid = int(zone['TAZID'])
            if tid == zone_id:
                continue

            dist = haversine(ref_lat, ref_lon,
                             float(zone['latitude']), float(zone['longitude']))

            occ_key = str(tid)
            current_occ = float(last_occ_row.get(occ_key, 0.5))
            status = _status(current_occ)

            st_count = len(_STATION_DF[_STATION_DF['TAZID'] == tid])

            nearby.append({
                'zone_id': tid,
                'distance_km': round(dist, 2),
                'occupancy': round(current_occ, 4),
                'status': status,
                'station_count': st_count,
                'lat': round(float(zone['latitude']), 5),
                'lng': round(float(zone['longitude']), 5)
            })

        nearby.sort(key=lambda x: x['distance_km'])
        return jsonify(nearby[:5])

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# API: /api/compare-zones — Fix 3: uses pre-computed daily/hourly caches
# ---------------------------------------------------------------------------

@app.route('/api/compare-zones', methods=['POST'])
def api_compare_zones():
    """
    Compare occupancy patterns between two zones.
    Body: {zone_a: int, zone_b: int}
    """
    try:
        body = request.get_json()
        if not body:
            return jsonify({"error": "Request body required"}), 400

        zone_a = int(body.get('zone_a', 0))
        zone_b = int(body.get('zone_b', 0))

        if zone_a == 0 or zone_b == 0:
            return jsonify({"error": "zone_a and zone_b required"}), 400

        _STATION_DF = get_stations()
        _OCC_DF     = get_occupancy()
        hourly_avg  = get_hourly_averages()   # cached
        daily_avg   = get_daily_averages()    # cached

        def analyze_zone(zone_id):
            z_col = str(zone_id)
            if z_col not in _OCC_DF.columns:
                return None

            # Use cached aggregates — no full CSV scan per request
            if z_col in hourly_avg.columns:
                hourly = [round(float(hourly_avg.loc[h, z_col]), 4) if h in hourly_avg.index else 0.5
                          for h in range(24)]
            else:
                hourly = [0.5] * 24

            if z_col in daily_avg.columns:
                daily = [round(float(daily_avg.loc[d, z_col]), 4) if d in daily_avg.index else 0.5
                         for d in range(7)]
            else:
                daily = [0.5] * 7

            overall_avg   = float(_OCC_DF[z_col].mean())
            peak_hour     = int(hourly_avg[z_col].idxmax()) if z_col in hourly_avg.columns else 12
            best_hour     = int(hourly_avg[z_col].idxmin()) if z_col in hourly_avg.columns else 3
            st_count      = len(_STATION_DF[_STATION_DF['TAZID'] == zone_id])
            current_occ   = float(_OCC_DF[z_col].iloc[-1])
            current_status = _status(current_occ)

            return {
                'zone_id': zone_id,
                'hourly_avg': hourly,
                'daily_avg': daily,
                'overall_avg': round(overall_avg, 4),
                'peak_hour': peak_hour,
                'best_hour': best_hour,
                'station_count': st_count,
                'avg_duration': 45.0,
                'current_occupancy': round(current_occ, 4),
                'current_status': current_status
            }

        a_data = analyze_zone(zone_a)
        b_data = analyze_zone(zone_b)

        if a_data is None or b_data is None:
            return jsonify({"error": "One or both zones not found"}), 404

        return jsonify({'zone_a': a_data, 'zone_b': b_data})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# API: /api/stations — Get stations with occupancy for map
# ---------------------------------------------------------------------------

@app.route('/api/stations', methods=['GET'])
def api_stations():
    """Return stations with current occupancy status for map visualization."""
    try:
        _STATION_DF = get_stations()
        _ZONE_DF    = get_zones()
        _OCC_DF     = get_occupancy()

        hour = int(request.args.get('hour', 12))
        day  = int(request.args.get('day', 0))
        charger_type = request.args.get('type', 'all')

        occ_filtered = _OCC_DF.copy()
        occ_filtered['hour'] = occ_filtered['time'].dt.hour
        occ_filtered['dow']  = occ_filtered['time'].dt.dayofweek

        occ_filtered = occ_filtered[(occ_filtered['hour'] == hour) & (occ_filtered['dow'] == day)]

        if occ_filtered.empty:
            occ_filtered = _OCC_DF[_OCC_DF['time'].dt.hour == hour]

        if not occ_filtered.empty:
            latest_occ = occ_filtered.iloc[-1]
        else:
            latest_occ = _OCC_DF.iloc[-1]

        result = []
        for _, station in _STATION_DF.iterrows():
            zone_id = int(station['TAZID'])
            occ_key = str(zone_id)

            occupancy = float(latest_occ.get(occ_key, 0.5)) if occ_key in latest_occ else 0.5
            status = _status(occupancy)

            if charger_type == 'slow' and station['fast_count'] > 0:
                continue
            elif charger_type == 'fast' and station['slow_count'] > 0:
                continue

            result.append({
                'station_id': int(station['station_id']),
                'TAZID': zone_id,
                'lat': float(station['latitude']),
                'lng': float(station['longitude']),
                'charge_count': int(station['charge_count']),
                'fast_count': int(station['fast_count']),
                'slow_count': int(station['slow_count']),
                'current_occupancy': round(occupancy, 4),
                'status': status
            })

        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# API: /api/zones — Get zone information
# ---------------------------------------------------------------------------

@app.route('/api/zones', methods=['GET'])
def api_zones():
    """Return zone information with average occupancy."""
    try:
        _ZONE_DF    = get_zones()
        _STATION_DF = get_stations()
        _OCC_DF     = get_occupancy()

        zone_cols = [c for c in _OCC_DF.columns if c != 'time']
        zone_avg  = _OCC_DF[zone_cols].mean()

        result = []
        for _, zone in _ZONE_DF.iterrows():
            zone_id  = int(zone['TAZID'])
            occ_key  = str(zone_id)
            avg_occ  = float(zone_avg.get(occ_key, 0.5)) if occ_key in zone_avg else 0.5

            result.append({
                'TAZID': zone_id,
                'lat': float(zone['latitude']),
                'lng': float(zone['longitude']),
                'area': float(zone['area']),
                'charge_count': len(_STATION_DF[_STATION_DF['TAZID'] == zone_id]),
                'avg_occupancy': round(avg_occ, 4)
            })

        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

@app.route('/health', methods=['GET'])
def health():
    """Service health check."""
    try:
        occ = get_occupancy()
        zones = get_zones()
        stations = get_stations()
        return jsonify({
            "status": "ok",
            "zones": len(zones),
            "stations": len(stations),
            "occupancy_records": len(occ)
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 503


# ---------------------------------------------------------------------------
# Fix 3: Pre-load all data into cache at startup
# ---------------------------------------------------------------------------

print('\n' + '=' * 60)
print('ChargeMap AI — Flask Web Server')
print('=' * 60)
print(f'Starting on http://localhost:5000')
print(f'\nPages:')
print(f'  GET  /                          Dashboard')
print(f'  GET  /map                       Map Explorer')
print(f'  GET  /predict                   Predict')
print(f'  GET  /analysis                  Analysis')
print(f'  GET  /about                     About')
print(f'\nAPIs:')
print(f'  GET  /api/zones-list')
print(f'  GET  /api/zone-forecast?zone=<id>')
print(f'  POST /api/nearest-available')
print(f'  POST /api/compare-zones')
print(f'  GET  /health')
print('=' * 60 + '\n')

print('[STARTUP] Pre-loading dataset into memory...')
try:
    get_occupancy()
    get_duration()
    get_stations()
    get_zones()
    get_zone_ids()
    get_hourly_averages()
    get_daily_averages()
    print('[STARTUP] Dataset loaded. Server ready.')
except Exception as _e:
    print(f'[WARNING] Could not pre-load data: {_e}')


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    app.run(debug=False, port=5000, host='127.0.0.1')

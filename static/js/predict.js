/**
 * predict.js — ChargeMap AI
 * Handles the prediction form, gauge chart, and batch CSV prediction.
 */

// ---------------------------------------------------------------------------
// Fix 4: Toast notification helper
// ---------------------------------------------------------------------------
function showToast(message) {
  const toast = document.getElementById('toast');
  if (!toast) return;
  toast.textContent = message;
  toast.classList.add('show');
  setTimeout(() => {
    toast.classList.remove('show');
  }, 2500);
}


// ---------------------------------------------------------------------------
// Duration slider — live display
// ---------------------------------------------------------------------------
const durationInput = document.getElementById('p-duration');
const durationValue = document.getElementById('durationValue');

if (durationInput && durationValue) {
  durationInput.addEventListener('input', () => {
    durationValue.textContent = durationInput.value + ' min';
  });
}


// ---------------------------------------------------------------------------
// Slow chargers — computed field (total - fast)
// ---------------------------------------------------------------------------
function updateSlow() {
  const total = parseInt(document.getElementById('p-total')?.value || 0, 10);
  const fast  = parseInt(document.getElementById('p-fast')?.value  || 0, 10);
  const slowEl = document.getElementById('p-slow');
  if (slowEl) slowEl.value = Math.max(0, total - fast);
}

document.getElementById('p-total')?.addEventListener('input', updateSlow);
document.getElementById('p-fast')?.addEventListener('input',  updateSlow);
updateSlow();


// ---------------------------------------------------------------------------
// Day selector — weekend notice
// ---------------------------------------------------------------------------
const daySelect = document.getElementById('p-day');
const weekendNotice = document.getElementById('weekendNotice');

function updateWeekendNotice() {
  if (!daySelect || !weekendNotice) return;
  const val = parseInt(daySelect.value, 10);
  weekendNotice.textContent = val >= 5
    ? 'Weekend detected — expect higher occupancy'
    : '';
}

daySelect?.addEventListener('change', updateWeekendNotice);
updateWeekendNotice();


// ---------------------------------------------------------------------------
// Gauge chart (drawn on canvas using vanilla 2D API)
// ---------------------------------------------------------------------------
let gaugeCtx = null;

function drawGauge(canvas, value) {
  // value is 0–1 occupancy estimate
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.clientWidth || 300;
  const H = canvas.clientHeight || 160;
  canvas.width  = W;
  canvas.height = H;

  const cx    = W / 2;
  const cy    = H * 0.78;
  const r     = Math.min(W * 0.42, H * 0.72);
  const start = Math.PI;          // 180°
  const end   = 2 * Math.PI;     // 360° (full semicircle left→right)

  ctx.clearRect(0, 0, W, H);

  // Background arc (grey)
  ctx.beginPath();
  ctx.arc(cx, cy, r, start, end);
  ctx.strokeStyle = '#F3F4F6';
  ctx.lineWidth   = 14;
  ctx.lineCap     = 'round';
  ctx.stroke();

  // Coloured segments
  const segments = [
    { from: 0,    to: 0.5,  color: 'rgba(22,163,74,0.25)'  },
    { from: 0.5,  to: 0.8,  color: 'rgba(217,119,6,0.25)'  },
    { from: 0.8,  to: 1.0,  color: 'rgba(220,38,38,0.25)'  },
  ];
  segments.forEach(seg => {
    const sAngle = start + seg.from * Math.PI;
    const eAngle = start + seg.to   * Math.PI;
    ctx.beginPath();
    ctx.arc(cx, cy, r, sAngle, eAngle);
    ctx.strokeStyle = seg.color;
    ctx.lineWidth   = 14;
    ctx.lineCap     = 'butt';
    ctx.stroke();
  });

  // Value arc
  const valEnd = start + value * Math.PI;
  let arcColor;
  if (value < 0.5)       arcColor = '#16A34A';
  else if (value < 0.8)  arcColor = '#D97706';
  else                   arcColor = '#DC2626';

  ctx.beginPath();
  ctx.arc(cx, cy, r, start, valEnd);
  ctx.strokeStyle = arcColor;
  ctx.lineWidth   = 14;
  ctx.lineCap     = 'round';
  ctx.stroke();

  // Needle
  const needleAngle = start + value * Math.PI;
  const nx = cx + (r - 8) * Math.cos(needleAngle);
  const ny = cy + (r - 8) * Math.sin(needleAngle);
  ctx.beginPath();
  ctx.moveTo(cx, cy);
  ctx.lineTo(nx, ny);
  ctx.strokeStyle = '#111111';
  ctx.lineWidth   = 2;
  ctx.lineCap     = 'round';
  ctx.stroke();

  // Centre dot
  ctx.beginPath();
  ctx.arc(cx, cy, 5, 0, 2 * Math.PI);
  ctx.fillStyle = '#111111';
  ctx.fill();

  // Value label
  ctx.font = 'bold 20px -apple-system, sans-serif';
  ctx.fillStyle = '#111111';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText((value * 100).toFixed(0) + '%', cx, cy - r * 0.4);

  // Min / max labels
  ctx.font = '10px -apple-system, sans-serif';
  ctx.fillStyle = '#9CA3AF';
  ctx.textAlign = 'left';
  ctx.fillText('0%', cx - r - 4, cy + 16);
  ctx.textAlign = 'right';
  ctx.fillText('100%', cx + r + 4, cy + 16);
}


// ---------------------------------------------------------------------------
// Show prediction result
// ---------------------------------------------------------------------------
function showResult(data) {
  const placeholder  = document.getElementById('result-placeholder');
  const resultContent = document.getElementById('result-content');
  const badge        = document.getElementById('result-badge');
  const confPct      = document.getElementById('confidence-pct');
  const confBar      = document.getElementById('confidence-bar');
  const recBox       = document.getElementById('result-rec');
  const gaugeCanvas  = document.getElementById('gaugeChart');

  if (!placeholder || !resultContent) return;

  placeholder.classList.add('hidden');
  resultContent.classList.remove('hidden');

  // Badge
  const styleMap = {
    Available: { border: 'border-green-200', bg: 'bg-green-50', text: 'text-green-700', sub: 'text-green-600', msg: 'Stations are free in this zone' },
    Moderate:  { border: 'border-amber-200', bg: 'bg-amber-50',  text: 'text-amber-700',  sub: 'text-amber-600',  msg: 'Some stations may be in use'  },
    Congested: { border: 'border-red-200',   bg: 'bg-red-50',    text: 'text-red-700',    sub: 'text-red-600',    msg: 'High demand in this zone'      },
  };
  const s = styleMap[data.label] || styleMap.Moderate;
  badge.className = `border ${s.border} ${s.bg} rounded-lg p-6 text-center mb-5`;
  badge.innerHTML = `
    <h2 class="text-2xl font-semibold ${s.text}">${data.label}</h2>
    <p class="${s.sub} text-sm mt-1">${s.msg}</p>
  `;

  // Confidence bar
  const pct = Math.round(data.confidence * 100);
  confPct.textContent = pct + '%';
  confBar.style.width = pct + '%';

  // Gauge
  const gaugeVal = data.occupancy_pct !== undefined
    ? data.occupancy_pct / 100
    : data.occupancy_estimate;
  drawGauge(gaugeCanvas, gaugeVal);

  // Recommendation
  if (recBox) {
    recBox.querySelector('p').textContent = data.recommendation;
  }
}


// ---------------------------------------------------------------------------
// Form submit
// ---------------------------------------------------------------------------
const form       = document.getElementById('predict-form');
const predictBtn = document.getElementById('predict-btn');

form?.addEventListener('submit', async (e) => {
  e.preventDefault();

  predictBtn.textContent = 'Running...';
  predictBtn.disabled = true;

  const payload = {
    hour:         parseInt(document.getElementById('p-hour').value,  10),
    day_of_week:  parseInt(document.getElementById('p-day').value,   10),
    month:        parseInt(document.getElementById('p-month').value, 10),
    charge_count: parseInt(document.getElementById('p-total').value, 10),
    fast_count:   parseInt(document.getElementById('p-fast').value,  10),
    slow_count:   parseInt(document.getElementById('p-slow').value,  10),
    area:         parseFloat(document.getElementById('p-area').value),
    avg_duration: parseFloat(document.getElementById('p-duration').value),
    model:        document.getElementById('p-model').value,
  };

  try {
    const res = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await res.json();

    if (!res.ok) {
      throw new Error(data.error || 'Prediction failed');
    }

    showResult(data);
    showToast('Prediction complete');

  } catch (err) {
    const placeholder   = document.getElementById('result-placeholder');
    const resultContent = document.getElementById('result-content');
    if (placeholder)   placeholder.classList.add('hidden');
    if (resultContent) resultContent.classList.add('hidden');

    // Show error message in panel
    const panel = document.getElementById('result-panel');
    if (panel) {
      panel.innerHTML = `
        <div class="flex items-center justify-center h-full">
          <p class="text-sm text-gray-400 text-center">${err.message}</p>
        </div>`;
    }
    showToast('Prediction failed — check inputs');
  } finally {
    predictBtn.textContent = 'Run Prediction';
    predictBtn.disabled = false;
  }
});


// ---------------------------------------------------------------------------
// Batch CSV upload
// ---------------------------------------------------------------------------
const batchFile   = document.getElementById('batch-file');
const uploadLabel = document.getElementById('upload-label');
const batchResults = document.getElementById('batch-results');
const batchThead  = document.getElementById('batch-thead');
const batchTbody  = document.getElementById('batch-tbody');
const downloadBtn = document.getElementById('download-btn');

let batchData = null;  // holds parsed result for download

batchFile?.addEventListener('change', async () => {
  const file = batchFile.files[0];
  if (!file) return;

  uploadLabel.textContent = file.name + ' — processing...';

  const formData = new FormData();
  formData.append('file', file);
  formData.append('model', document.getElementById('p-model')?.value || 'Decision Tree');

  try {
    const res = await fetch('/api/batch-predict', {
      method: 'POST',
      body: formData,
    });
    const data = await res.json();

    if (!res.ok) {
      throw new Error(data.error || 'Batch prediction failed');
    }

    batchData = data;
    renderBatchTable(data);
    uploadLabel.textContent = `${file.name} — ${data.length} rows processed`;

  } catch (err) {
    uploadLabel.textContent = 'Error: ' + err.message;
  }
});


function renderBatchTable(rows) {
  if (!rows || !rows.length) return;
  batchResults.classList.remove('hidden');

  const cols = Object.keys(rows[0]);

  batchThead.innerHTML = cols.map(c =>
    `<th class="text-left py-3 px-4 text-xs font-medium text-gray-500 uppercase tracking-wider">${c}</th>`
  ).join('');

  batchTbody.innerHTML = rows.slice(0, 50).map(row => {
    const cells = cols.map(c => {
      let val = row[c];
      if (c === 'status') {
        const cls = {
          Available: 'text-green-700 bg-green-50 border border-green-200',
          Moderate:  'text-amber-700 bg-amber-50 border border-amber-200',
          Congested: 'text-red-700 bg-red-50 border border-red-200',
        }[val] || '';
        return `<td class="py-3 px-4"><span class="px-2 py-0.5 rounded text-xs ${cls}">${val}</span></td>`;
      }
      if (typeof val === 'number') val = val.toFixed ? val.toFixed(3) : val;
      return `<td class="py-3 px-4 text-gray-700">${val}</td>`;
    }).join('');
    return `<tr>${cells}</tr>`;
  }).join('');
}


downloadBtn?.addEventListener('click', () => {
  if (!batchData || !batchData.length) return;

  const cols = Object.keys(batchData[0]);
  const header = cols.join(',');
  const csvRows = batchData.map(row =>
    cols.map(c => {
      const v = row[c];
      return typeof v === 'string' && v.includes(',') ? `"${v}"` : v;
    }).join(',')
  );
  const csvString = [header, ...csvRows].join('\n');

  const blob = new Blob([csvString], { type: 'text/csv' });
  const url  = URL.createObjectURL(blob);
  const a    = document.createElement('a');
  a.href     = url;
  a.download = 'predictions.csv';
  a.click();
  URL.revokeObjectURL(url);
});


// ---------------------------------------------------------------------------
// Forecast Functions — 24-hour zone congestion
// ---------------------------------------------------------------------------

async function loadZoneList() {
  try {
    const res = await fetch('/api/zones-list');
    const zones = await res.json();
    const select = document.getElementById('forecastZoneSelect');
    if (!select) return;
    select.innerHTML = '';
    zones.forEach(zone => {
      const opt = document.createElement('option');
      opt.value = zone;
      opt.textContent = 'Zone ' + zone;
      select.appendChild(opt);
    });
    if (zones.length > 0) generateForecast(zones[0]);
  } catch(e) {
    console.error('Zone list load failed:', e);
  }
}

async function generateForecast(zoneId) {
  if (!zoneId) return;
  try {
    const res = await fetch('/api/zone-forecast?zone=' + zoneId);
    const data = await res.json();
    
    if (data.error) {
      console.error('Forecast error:', data.error);
      return;
    }

    const label = document.getElementById('forecastZoneLabel');
    if (label) label.textContent = 'Zone ' + zoneId + ' — 24-Hour Congestion Forecast';

    // Colors by occupancy
    const colors = data.map(d => {
      if (d.avg_occupancy < 0.33) return '#16A34A';
      if (d.avg_occupancy < 0.66) return '#D97706';
      return '#DC2626';
    });

    const labels = data.map(d => d.label);
    const values = data.map(d => Math.round(d.avg_occupancy * 100));

    // Destroy existing chart if any
    if (window.forecastChartInstance) {
      window.forecastChartInstance.destroy();
    }

    const ctx = document.getElementById('forecastChart');
    if (!ctx) return;

    window.forecastChartInstance = new Chart(ctx, {
      type: 'bar',
      data: {
        labels: labels,
        datasets: [{
          data: values,
          backgroundColor: colors,
          borderRadius: 3,
          borderSkipped: false
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: true,
        plugins: {
          legend: { display: false },
          tooltip: {
            backgroundColor: '#FFFFFF',
            titleColor: '#111111',
            bodyColor: '#6B7280',
            borderColor: '#E5E5E5',
            borderWidth: 1,
            callbacks: {
              label: (ctx) => 'Occupancy: ' + ctx.raw + '%'
            }
          }
        },
        scales: {
          x: {
            grid: { display: false },
            ticks: {
              color: '#9CA3AF',
              font: { size: 11 },
              maxRotation: 0
            }
          },
          y: {
            max: 100,
            grid: { color: '#F3F4F6' },
            ticks: {
              color: '#9CA3AF',
              font: { size: 11 },
              callback: (v) => v + '%'
            }
          }
        }
      }
    });

    // Find peak hour
    const peak = data.reduce((a, b) => a.avg_occupancy > b.avg_occupancy ? a : b);
    
    // Find best charging window (continuous available hours)
    const avail = data.filter(d => d.avg_occupancy < 0.33);
    const bestStart = avail.length > 0 ? avail[0].label : 'N/A';
    const bestEnd = avail.length > 0 ? avail[avail.length - 1].label : 'N/A';

    // Daily average
    const avg = data.reduce((s, d) => s + d.avg_occupancy, 0) / data.length;

    // Update stats
    document.getElementById('peakHour').textContent = peak.label;
    document.getElementById('bestWindow').textContent = bestStart + ' — ' + bestEnd;
    document.getElementById('avgOccupancy').textContent = Math.round(avg * 100) + '%';
    showToast('Forecast loaded');

  } catch(e) {
    console.error('Forecast generation failed:', e);
  }
}

document.addEventListener('DOMContentLoaded', () => {
  loadZoneList();
  
  const btn = document.getElementById('forecastBtn');
  if (btn) {
    btn.addEventListener('click', () => {
      const sel = document.getElementById('forecastZoneSelect');
      if (sel && sel.value) {
        generateForecast(sel.value);
      }
    });
  }

  // Auto-generate on zone selection change
  const sel = document.getElementById('forecastZoneSelect');
  if (sel) {
    sel.addEventListener('change', (e) => {
      if (e.target.value) generateForecast(e.target.value);
    });
  }
});

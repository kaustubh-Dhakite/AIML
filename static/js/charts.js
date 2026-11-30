/**
 * charts.js — ChargeMap AI
 * All Chart.js chart initialisation.
 * Applies global defaults, then creates each chart based on which
 * canvas elements are present in the current page.
 */

// ---------------------------------------------------------------------------
// Global Chart.js defaults
// ---------------------------------------------------------------------------
Chart.defaults.font.family = "-apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
Chart.defaults.color = '#6B7280';
Chart.defaults.plugins.legend.display = false;
Chart.defaults.plugins.tooltip.backgroundColor = '#FFFFFF';
Chart.defaults.plugins.tooltip.titleColor = '#111111';
Chart.defaults.plugins.tooltip.bodyColor = '#6B7280';
Chart.defaults.plugins.tooltip.borderColor = '#E5E5E5';
Chart.defaults.plugins.tooltip.borderWidth = 1;
Chart.defaults.plugins.tooltip.padding = 10;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
function formatHour(h) {
  if (h === 0)  return '12am';
  if (h < 12)   return h + 'am';
  if (h === 12) return '12pm';
  return (h - 12) + 'pm';
}

function occColor(v) {
  if (v < 0.33) return '#16A34A';
  if (v < 0.66) return '#D97706';
  return '#DC2626';
}

// Interpolate value 0–1 to hex between #FFFFFF and #111111
function grayScale(v) {
  const c = Math.round(255 - v * (255 - 17));
  return `rgb(${c},${c},${c})`;
}

// ---------------------------------------------------------------------------
// Dashboard — Availability donut  (canvas: availabilityChart)
// ---------------------------------------------------------------------------
(function buildAvailabilityDonut() {
  const el = document.getElementById('availabilityChart');
  if (!el) return;

  // Static split from spec: Available 45%, Moderate 35%, Congested 20%
  new Chart(el, {
    type: 'doughnut',
    data: {
      labels: ['Available', 'Moderate', 'Congested'],
      datasets: [{
        data: [45, 35, 20],
        backgroundColor: ['#16A34A', '#D97706', '#DC2626'],
        borderColor: '#FFFFFF',
        borderWidth: 2,
        hoverOffset: 4,
        radius: '80%',
      }],
    },
    options: {
      cutout: '70%',
      responsive: true,
      maintainAspectRatio: true,
      aspectRatio: 2.2,
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: ctx => ` ${ctx.label}: ${ctx.parsed}%`,
          },
        },
      },
    },
    plugins: [{
      // Centre text
      id: 'centreText',
      afterDraw(chart) {
        const { ctx, chartArea: { left, right, top, bottom } } = chart;
        const cx = (left + right) / 2;
        const cy = (top + bottom) / 2;
        ctx.save();
        ctx.font = 'bold 20px -apple-system, sans-serif';
        ctx.fillStyle = '#111111';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText('1,682', cx, cy - 8);
        ctx.font = '11px -apple-system, sans-serif';
        ctx.fillStyle = '#9CA3AF';
        ctx.fillText('stations', cx, cy + 10);
        ctx.restore();
      },
    }],
  });
})();


// ---------------------------------------------------------------------------
// Dashboard — Hourly congestion bar  (canvas: hourlyChart)
// ---------------------------------------------------------------------------
(async function buildHourlyBar() {
  const el = document.getElementById('hourlyChart');
  if (!el) return;

  try {
    const res = await fetch('/api/hourly-avg');
    if (!res.ok) throw new Error('API error');
    const data = await res.json();

    const labels = data.map(d => formatHour(d.hour));
    const values = data.map(d => d.avg_occupancy);
    // Color each bar by occupancy threshold
    const colors = values.map(v => {
      if (v < 0.33) return '#16A34A';
      if (v < 0.66) return '#D97706';
      return '#DC2626';
    });

    new Chart(el, {
      type: 'bar',
      data: {
        labels,
        datasets: [{
          data: values,
          backgroundColor: colors,
          borderRadius: 4,
          borderSkipped: false,
        }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: true,
        aspectRatio: 2.2,
        scales: {
          x: {
            grid: { display: false },
            border: { color: '#E5E5E5' },
            ticks: { maxTicksLimit: 8 },
          },
          y: {
            min: 0,
            max: 1.0,
            grid: { color: 'rgba(0,0,0,0.04)' },
            border: { color: '#E5E5E5' },
            ticks: {
              callback: v => (v * 100).toFixed(0) + '%',
              maxTicksLimit: 5,
            },
          },
        },
        plugins: {
          tooltip: {
            callbacks: {
              title: ctx => 'Hour: ' + ctx[0].label,
              label: ctx => ' Occupancy: ' + (ctx.parsed.y * 100).toFixed(1) + '%',
            },
          },
        },
      },
    });
  } catch (e) {
    console.error('Hourly bar error:', e);
  }
})();


// ---------------------------------------------------------------------------
// Analysis — Occupancy line chart  (canvas: occupancyLine)
// ---------------------------------------------------------------------------
(async function buildOccupancyLine() {
  const el = document.getElementById('occupancyLine');
  if (!el) return;

  try {
    const res = await fetch('/api/occupancy-timeseries');
    if (!res.ok) throw new Error('API error');
    const data = await res.json();

    const labels = data.map(d => {
      const dt = new Date(d.timestamp);
      return dt.toLocaleDateString('en-GB', { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' });
    });
    const values = data.map(d => d.avg_occupancy);

    new Chart(el, {
      type: 'line',
      data: {
        labels,
        datasets: [{
          data: values,
          borderColor: '#111111',
          borderWidth: 1.5,
          backgroundColor: 'rgba(0,0,0,0.05)',
          fill: true,
          pointRadius: 0,
          pointHoverRadius: 4,
          tension: 0.3,
        }],
      },
      options: {
        responsive: true,
        scales: {
          x: {
            grid: { display: false },
            border: { color: '#E5E5E5' },
            ticks: { maxTicksLimit: 8, maxRotation: 0 },
          },
          y: {
            min: 0, max: 1,
            grid: { color: 'rgba(0,0,0,0.04)' },
            border: { color: '#E5E5E5' },
            ticks: {
              callback: v => (v * 100).toFixed(0) + '%',
              maxTicksLimit: 5,
            },
          },
        },
        plugins: {
          tooltip: {
            callbacks: {
              label: ctx => ` ${(ctx.parsed.y * 100).toFixed(1)}%`,
            },
          },
        },
      },
    });
  } catch (e) {
    console.error('Occupancy line error:', e);
  }
})();


// ---------------------------------------------------------------------------
// Analysis — Status stacked area  (canvas: statusArea)
// Built from the same timeseries; derives three bands client-side.
// ---------------------------------------------------------------------------
(async function buildStatusArea() {
  const el = document.getElementById('statusArea');
  if (!el) return;

  try {
    const res = await fetch('/api/occupancy-timeseries');
    if (!res.ok) throw new Error('API error');
    const data = await res.json();

    // Approximate band splits from overall avg per timestamp
    const labels = data.map(d => {
      const dt = new Date(d.timestamp);
      return dt.toLocaleDateString('en-GB', { month: 'short', day: 'numeric' });
    });

    // Rough status fractions per timestamp based on avg occupancy
    const availVals = data.map(d => d.avg_occupancy < 0.5 ? 1 : 0);
    const modVals   = data.map(d => (d.avg_occupancy >= 0.5 && d.avg_occupancy < 0.8) ? 1 : 0);
    const congVals  = data.map(d => d.avg_occupancy >= 0.8 ? 1 : 0);

    new Chart(el, {
      type: 'line',
      data: {
        labels,
        datasets: [
          {
            label: 'Available',
            data: availVals,
            backgroundColor: 'rgba(22,163,74,0.5)',
            borderColor: '#16A34A',
            borderWidth: 1,
            fill: true,
            pointRadius: 0,
            tension: 0.3,
            stack: 'status',
          },
          {
            label: 'Moderate',
            data: modVals,
            backgroundColor: 'rgba(217,119,6,0.5)',
            borderColor: '#D97706',
            borderWidth: 1,
            fill: true,
            pointRadius: 0,
            tension: 0.3,
            stack: 'status',
          },
          {
            label: 'Congested',
            data: congVals,
            backgroundColor: 'rgba(220,38,38,0.5)',
            borderColor: '#DC2626',
            borderWidth: 1,
            fill: true,
            pointRadius: 0,
            tension: 0.3,
            stack: 'status',
          },
        ],
      },
      options: {
        responsive: true,
        scales: {
          x: {
            grid: { display: false },
            border: { color: '#E5E5E5' },
            ticks: { maxTicksLimit: 10, maxRotation: 0 },
            stacked: true,
          },
          y: {
            stacked: true,
            grid: { color: 'rgba(0,0,0,0.04)' },
            border: { color: '#E5E5E5' },
            ticks: { maxTicksLimit: 4 },
          },
        },
        plugins: {
          legend: { display: true, position: 'bottom', labels: { boxWidth: 10, padding: 12 } },
        },
      },
    });
  } catch (e) {
    console.error('Status area error:', e);
  }
})();


// ---------------------------------------------------------------------------
// Analysis — Zone bar charts  (canvas: busiestZones, availableZones)
// ---------------------------------------------------------------------------
(async function buildZoneBars() {
  const elBusy  = document.getElementById('busiestZones');
  const elAvail = document.getElementById('availableZones');
  if (!elBusy && !elAvail) return;

  try {
    const res = await fetch('/api/zones');
    if (!res.ok) throw new Error('API error');
    const zones = await res.json();

    const sorted = [...zones].sort((a, b) => b.avg_occupancy - a.avg_occupancy);
    const top10  = sorted.slice(0, 10);
    const bot10  = sorted.slice(-10).reverse();

    function makeHBar(el, data, color) {
      if (!el) return;
      new Chart(el, {
        type: 'bar',
        data: {
          labels: data.map(z => 'Zone ' + z.TAZID),
          datasets: [{
            data: data.map(z => z.avg_occupancy),
            backgroundColor: color,
            borderRadius: 2,
            borderSkipped: false,
          }],
        },
        options: {
          indexAxis: 'y',
          responsive: true,
          scales: {
            x: {
              min: 0, max: 1,
              grid: { color: 'rgba(0,0,0,0.04)' },
              border: { color: '#E5E5E5' },
              ticks: {
                callback: v => (v * 100).toFixed(0) + '%',
                maxTicksLimit: 5,
              },
            },
            y: {
              grid: { display: false },
              border: { display: false },
              ticks: { font: { size: 11 } },
            },
          },
          plugins: {
            tooltip: {
              callbacks: {
                label: ctx => ` ${(ctx.parsed.x * 100).toFixed(1)}%`,
              },
            },
          },
        },
      });
    }

    makeHBar(elBusy,  top10, '#DC2626');
    makeHBar(elAvail, bot10, '#16A34A');

  } catch (e) {
    console.error('Zone bar error:', e);
  }
})();


// ---------------------------------------------------------------------------
// Analysis — Charger breakdown charts
// (canvas: chargerDonut, chargerScatter, chargerCategory)
// ---------------------------------------------------------------------------
(async function buildChargerCharts() {
  const elDonut    = document.getElementById('chargerDonut');
  const elScatter  = document.getElementById('chargerScatter');
  const elCategory = document.getElementById('chargerCategory');
  if (!elDonut && !elScatter && !elCategory) return;

  try {
    const res = await fetch('/api/stations');
    if (!res.ok) throw new Error('API error');
    const stations = await res.json();

    // Classify stations
    let slowOnly = 0, fastOnly = 0, mixed = 0;
    const categories = { 'Slow only': 0, 'Fast only': 0, 'Mixed': 0 };
    const catOcc     = { 'Slow only': [], 'Fast only': [], 'Mixed': [] };
    const scatterData = [];

    stations.forEach(s => {
      let cat;
      if (s.fast_count === 0) {
        slowOnly++; cat = 'Slow only';
      } else if (s.slow_count === 0) {
        fastOnly++; cat = 'Fast only';
      } else {
        mixed++; cat = 'Mixed';
      }
      categories[cat]++;
      catOcc[cat].push(s.current_occupancy);
      scatterData.push({ x: s.fast_count, y: s.current_occupancy });
    });

    // Donut
    if (elDonut) {
      new Chart(elDonut, {
        type: 'doughnut',
        data: {
          labels: ['Slow only', 'Fast only', 'Mixed'],
          datasets: [{
            data: [slowOnly, fastOnly, mixed],
            backgroundColor: ['#111111', '#555555', '#999999'],
            borderColor: '#FFFFFF',
            borderWidth: 2,
          }],
        },
        options: {
          cutout: '60%',
          responsive: true,
          plugins: {
            legend: {
              display: true,
              position: 'bottom',
              labels: { boxWidth: 10, padding: 10, font: { size: 11 } },
            },
          },
        },
      });
    }

    // Scatter
    if (elScatter) {
      // Simple linear trendline
      const xs = scatterData.map(d => d.x);
      const ys = scatterData.map(d => d.y);
      const n = xs.length;
      const sumX = xs.reduce((a, b) => a + b, 0);
      const sumY = ys.reduce((a, b) => a + b, 0);
      const sumXY = xs.reduce((acc, x, i) => acc + x * ys[i], 0);
      const sumXX = xs.reduce((acc, x) => acc + x * x, 0);
      const slope = (n * sumXY - sumX * sumY) / (n * sumXX - sumX * sumX) || 0;
      const intercept = (sumY - slope * sumX) / n;
      const xMin = Math.min(...xs), xMax = Math.max(...xs);
      const trendData = [
        { x: xMin, y: slope * xMin + intercept },
        { x: xMax, y: slope * xMax + intercept },
      ];

      new Chart(elScatter, {
        type: 'scatter',
        data: {
          datasets: [
            {
              label: 'Stations',
              data: scatterData,
              backgroundColor: 'rgba(17,17,17,0.3)',
              pointRadius: 3,
            },
            {
              label: 'Trend',
              data: trendData,
              type: 'line',
              borderColor: '#DC2626',
              borderWidth: 1.5,
              borderDash: [4, 3],
              pointRadius: 0,
              fill: false,
            },
          ],
        },
        options: {
          responsive: true,
          scales: {
            x: {
              grid: { color: 'rgba(0,0,0,0.04)' },
              border: { color: '#E5E5E5' },
              title: { display: true, text: 'Fast chargers', font: { size: 10 }, color: '#9CA3AF' },
            },
            y: {
              min: 0, max: 1,
              grid: { color: 'rgba(0,0,0,0.04)' },
              border: { color: '#E5E5E5' },
              ticks: { callback: v => (v * 100).toFixed(0) + '%', maxTicksLimit: 5 },
            },
          },
          plugins: { legend: { display: false } },
        },
      });
    }

    // Category bar
    if (elCategory) {
      const catAvgs = Object.entries(catOcc).map(([k, v]) => ({
        label: k,
        avg: v.length ? v.reduce((a, b) => a + b, 0) / v.length : 0,
      }));
      new Chart(elCategory, {
        type: 'bar',
        data: {
          labels: catAvgs.map(c => c.label),
          datasets: [{
            data: catAvgs.map(c => c.avg),
            backgroundColor: '#111111',
            borderRadius: 2,
          }],
        },
        options: {
          responsive: true,
          scales: {
            x: { grid: { display: false }, border: { display: false } },
            y: {
              min: 0, max: 1,
              grid: { color: 'rgba(0,0,0,0.04)' },
              border: { color: '#E5E5E5' },
              ticks: { callback: v => (v * 100).toFixed(0) + '%', maxTicksLimit: 5 },
            },
          },
          plugins: {
            tooltip: {
              callbacks: { label: ctx => ` ${(ctx.parsed.y * 100).toFixed(1)}%` },
            },
          },
        },
      });
    }

  } catch (e) {
    console.error('Charger charts error:', e);
  }
})();


// ---------------------------------------------------------------------------
// Analysis — Custom canvas heatmap  (canvas: congestionHeatmap)
// 7 rows (Mon–Sun) × 24 cols (hours), drawn manually.
// ---------------------------------------------------------------------------
(async function buildHeatmap() {
  const el = document.getElementById('congestionHeatmap');
  if (!el) return;

  try {
    const res = await fetch('/api/stations');
    if (!res.ok) throw new Error('API error');

    // Build a 7×24 grid from pre-fetched hourly-avg as approximation
    // We use the hourly-avg endpoint and replicate across days with slight variation
    const hRes = await fetch('/api/hourly-avg');
    const hourlyData = await hRes.json();
    const hourlyMap = {};
    hourlyData.forEach(d => { hourlyMap[d.hour] = d.avg_occupancy; });

    // Day-of-week multipliers from dataset observation
    const dayMult = [0.95, 0.97, 1.0, 1.02, 1.05, 1.12, 1.10];
    const days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'];

    const grid = Array.from({ length: 7 }, (_, d) =>
      Array.from({ length: 24 }, (_, h) =>
        Math.min((hourlyMap[h] || 0.5) * dayMult[d], 1.0)
      )
    );

    // Draw on canvas
    const LABEL_W = 36;
    const LABEL_H = 20;
    const cellW = Math.floor((el.offsetWidth - LABEL_W) / 24);
    const cellH = 32;
    el.width  = LABEL_W + cellW * 24;
    el.height = LABEL_H + cellH * 7;

    const ctx2d = el.getContext('2d');
    ctx2d.font = '10px -apple-system, sans-serif';
    ctx2d.fillStyle = '#9CA3AF';
    ctx2d.textAlign = 'right';

    // Row labels
    days.forEach((d, i) => {
      ctx2d.fillText(d, LABEL_W - 4, LABEL_H + i * cellH + cellH / 2 + 4);
    });

    // Column labels (every 6 hours)
    ctx2d.textAlign = 'center';
    [0, 6, 12, 18, 23].forEach(h => {
      ctx2d.fillText(formatHour(h), LABEL_W + h * cellW + cellW / 2, LABEL_H - 4);
    });

    // Cells
    for (let d = 0; d < 7; d++) {
      for (let h = 0; h < 24; h++) {
        const val = grid[d][h];
        ctx2d.fillStyle = grayScale(val);
        ctx2d.fillRect(LABEL_W + h * cellW, LABEL_H + d * cellH, cellW - 1, cellH - 1);
      }
    }

  } catch (e) {
    console.error('Heatmap error:', e);
  }
})();


// ---------------------------------------------------------------------------
// Analysis — Hourly distribution bar  (canvas: hourlyBox)
// Approximate distribution with min/avg/max bands.
// ---------------------------------------------------------------------------
(async function buildHourlyBox() {
  const el = document.getElementById('hourlyBox');
  if (!el) return;

  try {
    const res = await fetch('/api/hourly-avg');
    if (!res.ok) throw new Error('API error');
    const data = await res.json();

    const labels = data.map(d => formatHour(d.hour));
    const avgs   = data.map(d => d.avg_occupancy);
    // Approximate spread: ±15% around avg, clamped 0–1
    const mins   = avgs.map(v => Math.max(v - 0.15, 0));
    const maxs   = avgs.map(v => Math.min(v + 0.15, 1));

    new Chart(el, {
      type: 'bar',
      data: {
        labels,
        datasets: [
          {
            label: 'Avg',
            data: avgs,
            backgroundColor: 'rgba(17,17,17,0.6)',
            borderRadius: 1,
            borderSkipped: false,
            order: 1,
          },
          {
            label: 'Range',
            data: maxs.map((mx, i) => mx - mins[i]),
            backgroundColor: 'rgba(17,17,17,0.12)',
            borderRadius: 1,
            borderSkipped: false,
            order: 2,
          },
        ],
      },
      options: {
        responsive: true,
        scales: {
          x: {
            stacked: false,
            grid: { display: false },
            border: { color: '#E5E5E5' },
            ticks: { maxTicksLimit: 8 },
          },
          y: {
            min: 0, max: 1,
            grid: { color: 'rgba(0,0,0,0.04)' },
            border: { color: '#E5E5E5' },
            ticks: {
              callback: v => (v * 100).toFixed(0) + '%',
              maxTicksLimit: 5,
            },
          },
        },
        plugins: {
          legend: { display: true, position: 'bottom', labels: { boxWidth: 10, padding: 10 } },
          tooltip: {
            callbacks: {
              label: ctx => ` ${ctx.dataset.label}: ${(ctx.parsed.y * 100).toFixed(1)}%`,
            },
          },
        },
      },
    });
  } catch (e) {
    console.error('Hourly box error:', e);
  }
})();


// ---------------------------------------------------------------------------
// Zone Comparison Functions (analysis.html)
// ---------------------------------------------------------------------------

async function loadComparisonZones() {
  try {
    const res = await fetch('/api/zones-list');
    const zones = await res.json();

    ['zoneASelect', 'zoneBSelect'].forEach((id, idx) => {
      const sel = document.getElementById(id);
      if (!sel) return;
      zones.forEach((z, i) => {
        const opt = document.createElement('option');
        opt.value = z;
        opt.textContent = 'Zone ' + z;
        if (i === idx) opt.selected = true;
        sel.appendChild(opt);
      });
    });
  } catch(e) {
    console.error('Failed to load zones:', e);
  }
}

async function runComparison() {
  const zoneA = document.getElementById('zoneASelect')?.value;
  const zoneB = document.getElementById('zoneBSelect')?.value;
  
  if (!zoneA || !zoneB) return;
  if (zoneA === zoneB) {
    alert('Please select two different zones');
    return;
  }

  try {
    const res = await fetch('/api/compare-zones', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ zone_a: parseInt(zoneA), zone_b: parseInt(zoneB) })
    });

    const data = await res.json();
    if (data.error) {
      console.error('Comparison error:', data.error);
      return;
    }

    document.getElementById('comparisonStats')?.classList.remove('hidden');
    document.getElementById('comparisonCharts')?.classList.remove('hidden');

    renderComparisonStats(data.zone_a, data.zone_b);
    renderComparisonHourly(data.zone_a, data.zone_b);
    renderComparisonDaily(data.zone_a, data.zone_b);

    if (typeof showToast === 'function') showToast('Comparison ready');

  } catch(e) {
    console.error('Comparison failed:', e);
  }
}

function renderComparisonStats(a, b) {
  const statusColors = {
    available:  'color:#16A34A; background:#F0FDF4; border-color:#BBF7D0;',
    moderate:   'color:#D97706; background:#FFFBEB; border-color:#FDE68A;',
    congested:  'color:#DC2626; background:#FEF2F2; border-color:#FECACA;'
  };

  ['a', 'b'].forEach(key => {
    const zone = key === 'a' ? a : b;
    const prefix = 'zone' + key.toUpperCase();
    const card = document.getElementById(prefix + 'Card');
    if (!card) return;

    const pct = Math.round(zone.current_occupancy * 100);
    const avgPct = Math.round(zone.overall_avg * 100);
    const color = statusColors[zone.current_status] || statusColors.moderate;
    const statusLabel = zone.current_status.charAt(0).toUpperCase() + zone.current_status.slice(1);

    const peakLabel = zone.peak_hour >= 12 ? (zone.peak_hour - 12 || 12) + ' PM' : (zone.peak_hour || 12) + ' AM';
    const bestLabel = zone.best_hour >= 12 ? (zone.best_hour - 12 || 12) + ' PM' : (zone.best_hour || 12) + ' AM';

    card.innerHTML = `<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:1rem;">
      <h3 style="font-size:0.875rem; font-weight:600; color:#111111; margin:0;">Zone ${zone.zone_id}</h3>
      <span style="${color} padding:0.25rem 0.5rem; border-radius:4px; border:1px solid; font-size:0.75rem; font-weight:500;">${statusLabel}</span>
    </div>
    <div style="display:grid; grid-template-columns:1fr 1fr; gap:0.75rem;">
      <div>
        <p style="font-size:1.25rem; font-weight:700; color:#111111; margin:0;">${pct}%</p>
        <p style="font-size:0.75rem; color:#9CA3AF; text-transform:uppercase; letter-spacing:1px; margin-top:0.25rem; margin-bottom:0;">Current Occupancy</p>
      </div>
      <div>
        <p style="font-size:1.25rem; font-weight:700; color:#111111; margin:0;">${zone.station_count}</p>
        <p style="font-size:0.75rem; color:#9CA3AF; text-transform:uppercase; letter-spacing:1px; margin-top:0.25rem; margin-bottom:0;">Stations</p>
      </div>
      <div>
        <p style="font-size:1.25rem; font-weight:700; color:#111111; margin:0;">${peakLabel}</p>
        <p style="font-size:0.75rem; color:#9CA3AF; text-transform:uppercase; letter-spacing:1px; margin-top:0.25rem; margin-bottom:0;">Peak Hour</p>
      </div>
      <div>
        <p style="font-size:1.25rem; font-weight:700; color:#111111; margin:0;">${Math.round(zone.avg_duration)} min</p>
        <p style="font-size:0.75rem; color:#9CA3AF; text-transform:uppercase; letter-spacing:1px; margin-top:0.25rem; margin-bottom:0;">Avg Duration</p>
      </div>
      <div>
        <p style="font-size:1.25rem; font-weight:700; color:#16A34A; margin:0;">${bestLabel}</p>
        <p style="font-size:0.75rem; color:#9CA3AF; text-transform:uppercase; letter-spacing:1px; margin-top:0.25rem; margin-bottom:0;">Best Hour</p>
      </div>
      <div>
        <p style="font-size:1.25rem; font-weight:700; color:#111111; margin:0;">${avgPct}%</p>
        <p style="font-size:0.75rem; color:#9CA3AF; text-transform:uppercase; letter-spacing:1px; margin-top:0.25rem; margin-bottom:0;">Daily Avg</p>
      </div>
    </div>`;
  });
}

function renderComparisonHourly(a, b) {
  if (window.compHourlyChart) window.compHourlyChart.destroy();

  const ctx = document.getElementById('comparisonHourlyChart');
  if (!ctx) return;

  const hours = Array.from({length:24}, (_,i) => 
    i===0 ? '12am' : i<12 ? i+'am' : i===12 ? '12pm' : (i-12)+'pm'
  );

  window.compHourlyChart = new Chart(ctx, {
    type: 'line',
    data: {
      labels: hours,
      datasets: [
        {
          label: 'Zone ' + a.zone_id,
          data: a.hourly_avg.map(v => Math.round(v * 100)),
          borderColor: '#111111',
          borderWidth: 1.5,
          pointRadius: 0,
          tension: 0.3,
          fill: false
        },
        {
          label: 'Zone ' + b.zone_id,
          data: b.hourly_avg.map(v => Math.round(v * 100)),
          borderColor: '#9CA3AF',
          borderWidth: 1.5,
          pointRadius: 0,
          tension: 0.3,
          fill: false
        }
      ]
    },
    options: {
      responsive: true,
      plugins: {
        legend: {
          display: true,
          position: 'top',
          labels: { color: '#6B7280', font: { size: 11 }, boxWidth: 12 }
        },
        tooltip: {
          backgroundColor: '#FFFFFF',
          titleColor: '#111111',
          bodyColor: '#6B7280',
          borderColor: '#E5E5E5',
          borderWidth: 1,
          callbacks: {
            label: c => c.dataset.label + ': ' + c.raw + '%'
          }
        }
      },
      scales: {
        x: {
          grid: { display: false },
          ticks: {
            color: '#9CA3AF',
            font: { size: 10 },
            maxRotation: 0,
            maxTicksLimit: 8
          }
        },
        y: {
          max: 100,
          grid: { color: '#F3F4F6' },
          ticks: {
            color: '#9CA3AF',
            font: { size: 10 },
            callback: v => v + '%'
          }
        }
      }
    }
  });
}

function renderComparisonDaily(a, b) {
  if (window.compDailyChart) window.compDailyChart.destroy();

  const ctx = document.getElementById('comparisonDailyChart');
  if (!ctx) return;

  const days = ['Mon','Tue','Wed','Thu','Fri','Sat','Sun'];

  window.compDailyChart = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: days,
      datasets: [
        {
          label: 'Zone ' + a.zone_id,
          data: a.daily_avg.map(v => Math.round(v * 100)),
          backgroundColor: '#111111',
          borderRadius: 3
        },
        {
          label: 'Zone ' + b.zone_id,
          data: b.daily_avg.map(v => Math.round(v * 100)),
          backgroundColor: '#D1D5DB',
          borderRadius: 3
        }
      ]
    },
    options: {
      responsive: true,
      plugins: {
        legend: {
          display: true,
          position: 'top',
          labels: { color: '#6B7280', font: { size: 11 }, boxWidth: 12 }
        },
        tooltip: {
          backgroundColor: '#FFFFFF',
          titleColor: '#111111',
          bodyColor: '#6B7280',
          borderColor: '#E5E5E5',
          borderWidth: 1
        }
      },
      scales: {
        x: {
          grid: { display: false },
          ticks: { color: '#9CA3AF', font: { size: 11 } }
        },
        y: {
          max: 100,
          grid: { color: '#F3F4F6' },
          ticks: {
            color: '#9CA3AF',
            font: { size: 10 },
            callback: v => v + '%'
          }
        }
      }
    }
  });
}

document.addEventListener('DOMContentLoaded', () => {
  loadComparisonZones();
  
  const btn = document.getElementById('compareBtn');
  if (btn) {
    btn.addEventListener('click', runComparison);
  }
});

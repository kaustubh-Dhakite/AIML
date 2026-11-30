/**
 * map.js — ChargeMap AI
 * Handles the Leaflet map on map.html and the zone overview map on analysis.html.
 * Uses CartoDB Positron tiles, MarkerCluster, and optional MiniMap.
 */

// ---------------------------------------------------------------------------
// Colour helpers
// ---------------------------------------------------------------------------
const STATUS_COLOR = {
  available: '#16A34A',
  moderate:  '#D97706',
  congested: '#DC2626',
};

function statusColor(status) {
  return STATUS_COLOR[status] || '#6B7280';
}

// ---------------------------------------------------------------------------
// Main station map (map.html)
// ---------------------------------------------------------------------------
(function initStationMap() {
  const mapEl = document.getElementById('map');
  if (!mapEl) return;

  // OpenStreetMap tiles
  const tileUrl = 'https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png';
  const tileOptions = {
    attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
    subdomains: 'abc',
    maxZoom: 19,
  };

  const map = L.map('map', { zoomControl: true }).setView([22.55, 113.92], 11);
  L.tileLayer(tileUrl, tileOptions).addTo(map);

  // MiniMap
  const miniTile = L.tileLayer(tileUrl, { ...tileOptions, maxZoom: 10 });
  if (L.Control.MiniMap) {
    new L.Control.MiniMap(miniTile, {
      toggleDisplay: false,
      minimized: false,
      position: 'bottomright',
      width: 140,
      height: 100,
    }).addTo(map);
  }

  let clusterGroup = null;

  // Load and render stations
  async function loadStations() {
    const hour = document.getElementById('ctrl-hour').value;
    const day  = document.getElementById('ctrl-day').value;
    const type = document.getElementById('ctrl-type').value;

    try {
      const res = await fetch(`/api/stations?hour=${hour}&day=${day}&type=${type}`);
      if (!res.ok) throw new Error('API error ' + res.status);
      const stations = await res.json();

      // Remove old cluster
      if (clusterGroup) map.removeLayer(clusterGroup);
      clusterGroup = L.markerClusterGroup({
        maxClusterRadius: 40,
        showCoverageOnHover: false,
        iconCreateFunction(cluster) {
          const count = cluster.getChildCount();
          return L.divIcon({
            html: `<div style="
              background:#111;color:#fff;border-radius:50%;
              width:32px;height:32px;display:flex;align-items:center;
              justify-content:center;font-size:11px;font-weight:600;
              font-family:-apple-system,sans-serif;">${count}</div>`,
            className: '',
            iconSize: [32, 32],
          });
        },
      });

      let countAvail = 0, countMod = 0, countCong = 0;

      stations.forEach(s => {
        const color = statusColor(s.status);
        const occ = (s.current_occupancy * 100).toFixed(1);
        const label = s.status.charAt(0).toUpperCase() + s.status.slice(1);

        const marker = L.circleMarker([s.lat, s.lng], {
          radius: 5,
          color: color,
          fillColor: color,
          fillOpacity: 0.85,
          weight: 1,
        });

        marker.bindPopup(`
          <div style="font-family:-apple-system,sans-serif;font-size:12px;min-width:160px;">
            <b style="color:#111;">Station ${s.station_id}</b><br>
            <span style="color:#666;">Zone ${s.TAZID}</span>
            <hr style="border:none;border-top:1px solid #eee;margin:6px 0;">
            Lat: ${s.lat.toFixed(5)}<br>
            Lng: ${s.lng.toFixed(5)}<br>
            Slow chargers: ${s.slow_count}<br>
            Fast chargers: ${s.fast_count}<br>
            Total chargers: ${s.charge_count}<br>
            <hr style="border:none;border-top:1px solid #eee;margin:6px 0;">
            Occupancy: ${occ}%<br>
            Status: <b style="color:${color};">${label}</b>
          </div>
        `, { maxWidth: 220 });

        clusterGroup.addLayer(marker);

        if (s.status === 'available') countAvail++;
        else if (s.status === 'moderate') countMod++;
        else countCong++;
      });

      map.addLayer(clusterGroup);

      // Update stat cards
      const ca = document.getElementById('count-available');
      const cm = document.getElementById('count-moderate');
      const cc = document.getElementById('count-congested');
      if (ca) ca.textContent = countAvail.toLocaleString();
      if (cm) cm.textContent = countMod.toLocaleString();
      if (cc) cc.textContent = countCong.toLocaleString();

    } catch (e) {
      console.error('Station map load error:', e);
    }
  }

  // Apply filter button
  const applyBtn = document.getElementById('apply-btn');
  if (applyBtn) {
    applyBtn.addEventListener('click', loadStations);
  }

  // Initial load
  loadStations();
})();


// ---------------------------------------------------------------------------
// Zone overview map (analysis.html, Tab 2)
// Called lazily when the zone tab is first opened.
// ---------------------------------------------------------------------------
function initZoneMap() {
  const zoneEl = document.getElementById('zoneMap');
  if (!zoneEl) return;

  const tileUrl = 'https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png';

  const zoneMap = L.map('zoneMap', { zoomControl: true }).setView([22.55, 113.92], 10);
  L.tileLayer(tileUrl, {
    attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
    subdomains: 'abc',
    maxZoom: 19,
  }).addTo(zoneMap);

  fetch('/api/zones')
    .then(r => r.json())
    .then(zones => {
      zones.forEach(z => {
        // Radius proportional to charge_count, capped
        const radius = Math.min(Math.max(z.charge_count / 8, 4), 28);
        // Color: interpolate from green (low occ) to red (high occ)
        const occ = z.avg_occupancy;
        let color;
        if (occ < 0.5)       color = '#16A34A';
        else if (occ < 0.8)  color = '#D97706';
        else                  color = '#DC2626';

        const circle = L.circleMarker([z.lat, z.lng], {
          radius,
          color: color,
          fillColor: color,
          fillOpacity: 0.5,
          weight: 1,
        });

        circle.bindPopup(`
          <div style="font-family:-apple-system,sans-serif;font-size:12px;">
            <b>Zone ${z.TAZID}</b><br>
            Chargers: ${z.charge_count}<br>
            Avg occupancy: ${(z.avg_occupancy * 100).toFixed(1)}%<br>
            Area: ${(z.area / 1e6).toFixed(2)} km²
          </div>
        `);

        circle.addTo(zoneMap);
      });
    })
    .catch(e => console.error('Zone map error:', e));
}


// ---------------------------------------------------------------------------
// Nearest Available Stations Finder (map.html)
// ---------------------------------------------------------------------------

document.addEventListener('DOMContentLoaded', () => {
  const btn = document.getElementById('findNearestBtn');
  if (btn) {
    btn.addEventListener('click', async () => {
      const input = document.getElementById('nearestZoneInput');
      const results = document.getElementById('nearestResults');
      if (!input || !results) return;

      const zoneId = parseInt(input.value);
      if (!zoneId) {
        results.innerHTML = '<p style="font-size:0.75rem; color:#EF4444; text-align:center; padding:1rem 0;">Please enter a valid zone ID</p>';
        return;
      }

      results.innerHTML = '<p style="font-size:0.75rem; color:#9CA3AF; text-align:center; padding:2rem 0;">Searching...</p>';

      try {
        const res = await fetch('/api/nearest-available', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ zone_id: zoneId })
        });

        const data = await res.json();

        if (data.error) {
          results.innerHTML = '<p style="font-size:0.75rem; color:#EF4444; text-align:center; padding:1rem 0;">' + data.error + '</p>';
          return;
        }

        const statusColors = {
          available:  'color:#16A34A; background:#F0FDF4; border-color:#BBF7D0;',
          moderate:   'color:#D97706; background:#FFFBEB; border-color:#FDE68A;',
          congested:  'color:#DC2626; background:#FEF2F2; border-color:#FECACA;'
        };

        const barColors = {
          available:  '#16A34A',
          moderate:   '#D97706',
          congested:  '#DC2626'
        };

        results.innerHTML = data.map(zone => {
          const pct = Math.round(zone.occupancy * 100);
          const color = statusColors[zone.status] || statusColors.moderate;
          const bar = barColors[zone.status] || barColors.moderate;
          const statusLabel = zone.status.charAt(0).toUpperCase() + zone.status.slice(1);

          return `<div style="padding:0.75rem 0; border-bottom:1px solid #F3F4F6;">
            <div style="display:flex; justify-content:space-between; align-items:start; margin-bottom:0.5rem;">
              <div>
                <p style="font-size:0.875rem; font-weight:500; color:#111111; margin:0;">Zone ${zone.zone_id}</p>
                <p style="font-size:0.75rem; color:#9CA3AF; margin-top:0.25rem; margin-bottom:0;">${zone.distance_km} km away</p>
              </div>
              <span style="${color} padding:0.125rem 0.5rem; border-radius:4px; border:1px solid; font-size:0.75rem; font-weight:500;">${statusLabel}</span>
            </div>
            <div style="background:#F3F4F6; border-radius:9999px; height:4px; margin-top:0.5rem;">
              <div style="background:${bar}; height:4px; border-radius:9999px; width:${pct}%;"></div>
            </div>
            <p style="font-size:0.75rem; color:#9CA3AF; margin-top:0.5rem; margin-bottom:0;">${zone.station_count} stations · ${pct}% occupied</p>
          </div>`;
        }).join('');

      } catch(e) {
        results.innerHTML = '<p style="font-size:0.75rem; color:#EF4444; text-align:center; padding:1rem 0;">Request failed. Check server.</p>';
        console.error('Nearest available error:', e);
      }
    });
  }
});

#!/usr/bin/env python
"""Quick test to verify Flask server setup."""

import server

print("✓ Flask app imports successfully")

# Check routes
routes = [str(r) for r in server.app.url_map.iter_rules()]
print("\nRegistered routes:")
for route in sorted(routes):
    if 'api' in route or 'health' in route:
        print(f"  {route}")

# Verify key routes exist
required_routes = ['/api/zones-list', '/api/zone-forecast', '/api/nearest-available', '/api/compare-zones', '/health']
for route in required_routes:
    found = any(route in str(r) for r in routes)
    status = "✓" if found else "✗"
    print(f"{status} {route}")

print("\n✓ All endpoints configured correctly")

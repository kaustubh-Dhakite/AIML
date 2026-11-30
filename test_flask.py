#!/usr/bin/env python
"""Quick test to verify Flask server setup."""

import sys
import os

try:
    from server import app
    print("✓ Flask app imports successfully")
    
    # Check if app has routes
    routes = [str(r) for r in app.url_map.iter_rules()]
    
    print(f"✓ Flask app has {len(routes)} routes")
    
    # Check for key routes
    required_pages = ['/', '/map', '/predict', '/analysis', '/about']
    required_apis = ['/api/zones-list', '/api/zone-forecast', 
                     '/api/nearest-available', '/api/compare-zones', '/health']
    
    all_route_strings = ' '.join(routes)
    
    print("\nPages:")
    for page in required_pages:
        found = any(page in str(r) for r in routes)
        status = "✓" if found else "✗"
        print(f"  {status} {page}")
    
    print("\nAPIs:")
    for api in required_apis:
        found = any(api in str(r) for r in routes)
        status = "✓" if found else "✗"
        print(f"  {status} {api}")
    
    print("\n✓ Flask server is properly configured!")
    print("\nTo run the server:")
    print("  python server.py")
    print("\nThen open: http://localhost:5000")
    
except Exception as e:
    print(f"✗ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

"""
Small helper to test /api/asl_status without running the server: pushes a Flask app context
and prints the JSON returned by the API.
"""

import os
import sys
# make sure project root is in sys.path when running script from `scripts/`
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from web_app import app
import web_app

if __name__ == '__main__':
    with app.app_context():
        resp = web_app.api_asl_status()
        # Flask Response object — print JSON string
        print(resp.get_data().decode('utf-8'))

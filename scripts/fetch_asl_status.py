#!/usr/bin/env python
import urllib.request
import json

url = 'http://127.0.0.1:5000/api/asl_status'
try:
    data = json.loads(urllib.request.urlopen(url).read().decode('utf-8'))
    print(json.dumps(data, indent=2))
except Exception as e:
    print('Error fetching status:', e)

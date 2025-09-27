import requests
url = "http://localhost:8000/detect"
data = {"text": "Hello world! This is a test to see if it's AI or not."}
try:
    res = requests.post(url, json=data)
    print(res.json())
except Exception as e:
    print("Request failed:", e)

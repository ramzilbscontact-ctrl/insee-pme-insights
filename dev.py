"""Simple dev server for the static dashboard"""
import http.server, os

os.chdir(os.path.join(os.path.dirname(__file__), 'public'))

class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Cache-Control', 'no-cache')
        super().end_headers()

print("🚀 Dev server: http://localhost:8501")
http.server.HTTPServer(('0.0.0.0', 8501), Handler).serve_forever()

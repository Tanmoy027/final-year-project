"""BD Legal Agentic RAG — Single-command launcher.

Starts the FastAPI server that serves BOTH the web UI and the REST API.

Usage:
    python run.py                  # default: http://localhost:8000
    python run.py --port 5000      # custom port
    python run.py --host 0.0.0.0   # allow LAN access
"""

import argparse
import sys
import webbrowser
import threading

# Ensure UTF-8 output on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def main():
    parser = argparse.ArgumentParser(description="BD Legal RAG — Web + API Server")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on (default: 8000)")
    parser.add_argument("--no-browser", action="store_true", help="Don't auto-open browser")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    if args.host == "0.0.0.0":
        display_url = f"http://localhost:{args.port}"
    else:
        display_url = url

    print()
    print("=" * 56)
    print("  BD Legal Agentic RAG")
    print("  Bangladeshi Law Assistant")
    print("=" * 56)
    print()
    print(f"  Web UI:    {display_url}")
    print(f"  API Docs:  {display_url}/docs")
    print(f"  Health:    {display_url}/health")
    print()
    print("  Press Ctrl+C to stop the server.")
    print("=" * 56)
    print()

    # Auto-open browser after a short delay
    if not args.no_browser:
        def open_browser():
            import time
            time.sleep(2)
            webbrowser.open(display_url)
        threading.Thread(target=open_browser, daemon=True).start()

    import uvicorn
    uvicorn.run(
        "bdlegal.app.api:app",
        host=args.host,
        port=args.port,
        reload=False,
        log_level="info",
    )


if __name__ == "__main__":
    main()

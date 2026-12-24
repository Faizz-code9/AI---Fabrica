import os, tempfile, subprocess, time, sys, urllib.request
with tempfile.TemporaryDirectory() as temp:
    proc=subprocess.Popen([sys.executable,'-m','uvicorn','server:app','--port','8793','--host','127.0.0.1','--log-level','warning'],env={**os.environ,'LOCALAPPDATA':temp})
    try:
        for attempt in range(20):
            if proc.poll() is not None: raise RuntimeError('Test server failed')
            try:
                urllib.request.urlopen('http://127.0.0.1:8793/',timeout=1).close()
                break
            except OSError: time.sleep(.3)
        subprocess.run(['node','test_ui.cjs'],check=True)
    finally:
        proc.terminate()
        proc.wait()

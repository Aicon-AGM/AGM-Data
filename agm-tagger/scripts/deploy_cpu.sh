#!/usr/bin/env bash
# Start a private CPU ingestion service as the current Linux user.
set -euo pipefail
umask 077
action=${1:-start}
case "$action" in start|stop|status|restart) ;; *) echo 'Usage: bash scripts/deploy_cpu.sh [start|stop|status|restart]' >&2; exit 2 ;; esac
[[ $# -le 1 && "$(uname -s)" == Linux ]] || { echo 'Run this script on Linux.' >&2; exit 2; }
src_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
runtime=$(realpath -m -- "${AGM_HOME:-$HOME/.local/state/agm-tagger-cpu}")
port=${AGM_PORT:-8765}
[[ "$port" =~ ^[1-9][0-9]{0,4}$ ]] && ((10#$port <= 65535)) || { echo 'Invalid AGM_PORT.' >&2; exit 2; }
if [[ "$runtime" == "/" || "$runtime" == "$(realpath -m -- "$HOME")" || "$runtime" == "$src_dir" ]]; then
    echo 'Choose a dedicated, separate AGM_HOME directory.' >&2
    exit 2
fi
if [[ ! -f "$runtime/.agm-cpu-install" ]]; then
    if [[ "$action" == stop || "$action" == status ]]; then
        echo "No AGM CPU installation at $runtime"
        [[ "$action" == stop ]] && exit 0 || exit 3
    fi
    if [[ -d "$runtime" && -n "$(ls -A -- "$runtime")" ]]; then
        echo "Refusing to write to a nonempty, unmarked directory: $runtime" >&2
        exit 2
    fi
    mkdir -p -- "$runtime"
    : > "$runtime/.agm-cpu-install"
fi
[[ -O "$runtime" && -O "$runtime/.agm-cpu-install" ]] || { echo 'AGM_HOME must be owned by this user.' >&2; exit 2; }
command -v flock >/dev/null || { echo 'The util-linux flock command is required.' >&2; exit 2; }
exec 9>"$runtime/.lifecycle.lock"
flock -w 30 9 || { echo 'Another AGM install or lifecycle action is in progress.' >&2; exit 1; }
venv_py="$runtime/.venv/bin/python"
driver=
for candidate in "${AGM_PYTHON:-}" "$venv_py" python3.12 python3.11 python3.13 python3; do
    [[ -n "$candidate" ]] || continue
    if command -v "$candidate" >/dev/null && "$candidate" -c 'import sys; sys.exit(not ((3, 11) <= sys.version_info[:2] < (3, 14)))' 2>/dev/null; then
        driver=$candidate
        break
    fi
done
if [[ -z "$driver" ]] && command -v uv >/dev/null; then
    driver=$(uv python find '>=3.11,<3.14' 2>/dev/null || true)
fi
[[ -n "$driver" ]] || { echo 'Install CPython 3.11–3.13 in your own account (e.g. uv python install 3.12), then rerun.' >&2; exit 2; }

# Process checks combine PID generation, uid, exact argv, and the actual listening socket.
# A pidfd pins the kernel process identity while sending a termination signal.
control() {
    "$driver" - "$1" "$runtime" "$port" <<'PY'
import json, os, signal, socket, subprocess, sys, time, urllib.request
from pathlib import Path

operation, runtime, requested_port = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])
pidfile = runtime / "service.json"
executable = str(runtime / ".venv/bin/python")
def argv(port):
    return [executable, "-m", "uvicorn", "agm_tagger.main:app", "--host", "127.0.0.1", "--port", str(port)]
def ticks(pid):
    # comm in /proc/pid/stat can contain spaces and parentheses.
    return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
def owned(meta):
    try:
        proc = Path("/proc") / str(meta["pid"])
        args = (proc / "cmdline").read_bytes().split(b"\0")
        return (meta["pid"] > 1 and proc.stat().st_uid == os.getuid() and
                ticks(meta["pid"]) == meta["start_ticks"] and
                args == [os.fsencode(x) for x in argv(meta["port"])] + [b""])
    except (OSError, ValueError, IndexError, TypeError, KeyError):
        return False
def listening(meta):
    target = f"0100007F:{meta['port']:04X}"
    inodes = {row[9] for line in Path("/proc/net/tcp").read_text().splitlines()[1:]
              if (row := line.split())[1] == target and row[3] == "0A"}
    for fd in (Path("/proc") / str(meta["pid"]) / "fd").iterdir():
        try:
            if os.readlink(fd) in {f"socket:[{n}]" for n in inodes}:
                return True
        except FileNotFoundError:
            continue
    return False
def healthy(meta):
    if not owned(meta): return False
    try:
        if not listening(meta): return False
        client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with client.open(f"http://127.0.0.1:{meta['port']}/healthz", timeout=2) as res:
            body = json.load(res)
        return body["status"] == "ok" and body["storage"] == "local" and owned(meta)
    except (OSError, ValueError, KeyError):
        return False
try:
    meta = json.loads(pidfile.read_text()) if pidfile.exists() else {}
except (OSError, ValueError):
    sys.exit("Invalid service.json. Inspect it and the listening process before retrying.")
if operation == "owned":
    sys.exit(0 if owned(meta) else 3)
if operation == "status":
    if healthy(meta):
        print(f"Healthy PID {meta['pid']} at http://127.0.0.1:{meta['port']}/")
        sys.exit(0)
    print("Process exists but health check failed." if owned(meta) else "Stopped.")
    sys.exit(1 if owned(meta) else 3)
if operation == "stop":
    if owned(meta):
        try:
            fd = os.pidfd_open(meta["pid"])
        except ProcessLookupError:
            fd = None
        if fd is not None:
            try:
                if owned(meta):
                    signal.pidfd_send_signal(fd, signal.SIGTERM)
            except ProcessLookupError:
                print("Process has already exited.")
            finally:
                os.close(fd)
        for _ in range(100):
            if not owned(meta):
                break
            time.sleep(0.1)
        if owned(meta):
            sys.exit("Shutdown still in progress. Inspect the service log and retry status.")
    pidfile.unlink(missing_ok=True)
    print("Stopped. Stored images and records remain in AGM_HOME.")
elif operation == "port":
    try:
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", requested_port))
    except OSError as err:
        sys.exit(f"Cannot use 127.0.0.1:{requested_port}: {err}. Pick AGM_PORT; other processes are untouched.")
elif operation == "start":
    env = os.environ.copy()
    env.update(AGM_IMPORT_ROOT=str(runtime/"imports"), AGM_DATA_ROOT=str(runtime/"state"),
               AGM_S3_ENDPOINT="", AGM_S3_PUBLIC_ENDPOINT="", PYTHONUNBUFFERED="1")
    with (runtime/"logs"/"service.log").open("ab") as log:
        child = subprocess.Popen(argv(requested_port), cwd=runtime, env=env, stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=log, close_fds=True, start_new_session=True)
    try:
        meta = {"pid":child.pid, "port":requested_port, "start_ticks":ticks(child.pid)}
        tmp = pidfile.with_suffix(".tmp")
        tmp.write_text(json.dumps(meta))
        os.replace(tmp,pidfile)
        for _ in range(100):
            if child.poll() is not None:
                sys.exit(f"Startup exited ({child.returncode}); inspect logs/service.log.")
            if healthy(meta):
                print(f"Healthy PID {child.pid} at http://127.0.0.1:{requested_port}/")
                sys.exit(0)
            time.sleep(0.15)
    except BaseException as exc:
        if not (isinstance(exc, SystemExit) and exc.code == 0) and child.poll() is None:
            child.terminate()
        raise
    child.terminate()
    sys.exit("Startup timed out. Inspect logs/service.log.")
PY
}
case "$action" in
    status) control status; exit $? ;;
    stop) control stop; exit 0 ;;
    restart) control stop ;;
    start)
        if control owned; then
            control status
            echo 'Already started. To apply a new release or port, use restart.'
            exit 0
        fi ;;
esac
control port
mkdir -p -- "$runtime/imports" "$runtime/state" "$runtime/logs"
if [[ ! -x "$venv_py" ]]; then
    if ! "$driver" -m venv --without-pip "$runtime/.venv"; then
        command -v uv >/dev/null || { echo 'Install a user-level uv or ask the administrator for python3-venv.' >&2; exit 2; }
        uv venv --python "$driver" --allow-existing "$runtime/.venv"
    fi
fi
if ! "$venv_py" -m pip --version >/dev/null 2>&1; then
    if ! "$venv_py" -m ensurepip --upgrade >/dev/null 2>&1; then
        "$venv_py" - <<'PY'
import hashlib, json, os, subprocess, sys, tempfile, urllib.request
from pathlib import Path
from urllib.parse import urlsplit

name = "pip-25.3-py3-none-any.whl"
trusted = "9655943313a94722b7774661c21049070f6bbb0a1516bf02f7c8d5d9201514cd"
try:
    if os.environ.get("AGM_PIP_WHEEL"):
        content = Path(os.environ["AGM_PIP_WHEEL"]).read_bytes()
    else:
        with urllib.request.urlopen("https://pypi.org/pypi/pip/25.3/json", timeout=20) as response:
            release = json.load(response)
        entry = next(row for row in release["urls"] if row["filename"] == name)
        url = urlsplit(entry["url"])
        if (entry["digests"]["sha256"] != trusted or url.scheme != "https"
                or url.hostname != "files.pythonhosted.org"):
            sys.exit("Unexpected pip bootstrap metadata.")
        with urllib.request.urlopen(entry["url"], timeout=30) as response:
            content = response.read(3 * 1024 * 1024)
    if hashlib.sha256(content).hexdigest() != trusted:
        sys.exit("pip bootstrap wheel digest mismatch.")
    with tempfile.TemporaryDirectory() as directory:
        wheel = Path(directory) / name
        wheel.write_bytes(content)
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--ignore-installed", str(wheel)],
                       env={**os.environ, "PYTHONPATH": str(wheel)}, check=True)
except (OSError, ValueError, KeyError, StopIteration) as err:
    sys.exit(f"pip bootstrap unavailable ({type(err).__name__}). Supply the pinned {name} via AGM_PIP_WHEEL and retry.")
PY
    fi
fi
fingerprint=$("$driver" - "$src_dir" <<'PY'
import hashlib, sys
from pathlib import Path
root = Path(sys.argv[1])
paths = [root/"pyproject.toml", root/"constraints.txt", root/"configs"/"models.yaml", root/"tools"/"gold-notebook.html"]
paths.extend(p for p in (root/"src"/"agm_tagger").rglob("*") if p.is_file() and "__pycache__" not in p.parts)
d = hashlib.sha256()
for p in sorted(paths):
    d.update(str(p.relative_to(root)).encode() + b"\0" + hashlib.sha256(p.read_bytes()).digest())
print(d.hexdigest())
PY
)
if [[ ! -f "$runtime/install.sha256" || "$(cat "$runtime/install.sha256")" != "$fingerprint" ]] || ! "$venv_py" -c 'from agm_tagger.main import app' >/dev/null 2>&1; then
    (cd "$src_dir" && "$venv_py" -m pip install -c constraints.txt .)
    "$venv_py" -c 'from agm_tagger.main import app'
    echo "$fingerprint" > "$runtime/install.sha256.tmp"
    mv -f -- "$runtime/install.sha256.tmp" "$runtime/install.sha256"
fi
control start
echo "Imports: $runtime/imports"
echo "Log: $runtime/logs/service.log"

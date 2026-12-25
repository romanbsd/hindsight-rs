#!/usr/bin/env python3
"""Move a Docker Python Hindsight (embedded PostgreSQL) to local PostgreSQL and the Rust server.

    make agent ui                               # build the binaries and the dashboard first
    scripts/migrate-docker-hindsight.py         # dump, stop the container, restore, migrate, start, verify
    scripts/migrate-docker-hindsight.py stop    # stop the Rust server and dashboard
    scripts/migrate-docker-hindsight.py start   # start them again, e.g. after a reboot

The API process is suspended (SIGSTOP) while it is dumped, so nothing it acknowledged can be
missing from the dump. The container is stopped only after every row in the dump has been counted
against the source. It is never removed, and is started again if a later step fails.

--rehearse does everything against a live snapshot without suspending or stopping the container.
Use it with another --state-dir, --port, --ui-port, and --database or PGPORT.
The local server is selected with PGHOST, PGPORT and PGUSER (default 127.0.0.1:5432 and $USER).
"""

import argparse
import contextlib
import getpass
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "hindsight"
ONNXRUNTIME = "onnxruntime==1.31.0"  # The version pinned by the reference's uv.lock.
BINARIES = ("hindsight-api", "hindsight-worker", "hindsight-admin")
SESSIONS = {"api": "hindsight-rs", "ui": "hindsight-rs-ui"}
# Values that describe the container rather than the deployment.
DROPPED = {"DATABASE_URL", "MIGRATION_DATABASE_URL", "HOST", "PORT", "WORKER_ID", "HEALTH_URL"}
COUNTS = """SELECT format('%I.%I',n.nspname,c.relname),
  (xpath('/row/c/text()',query_to_xml(format('SELECT count(*) c FROM %I.%I',n.nspname,c.relname),false,true,'')))[1]
  FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
  WHERE c.relkind='r' AND n.nspname !~ '^pg_' AND n.nspname<>'information_schema' ORDER BY 1"""

# Runs inside the container. The password is read there and never leaves it.
CONTAINER_PG = """
import json,os,pathlib,sys
home=pathlib.Path.home()/'.pg0/instances/hindsight'
info=json.loads((home/'instance.json').read_text())
tool=pathlib.Path(info['installation_dir'])/info['version']/'bin'/sys.argv[1]
if sys.argv[1]=='pg_ctl':
    os.execv(tool,[str(tool),'-D',info['data_dir'],*sys.argv[2:]])
os.environ['PGPASSWORD']=info['password']
os.execv(tool,[str(tool),'-h','127.0.0.1','-p',str(info['port']),'-U',info['username'],'-d',info['database'],*sys.argv[2:]])
"""
# Signal the Python API and worker processes, then print their states.
CONTAINER_SIGNAL = """
import os,pathlib,signal,sys,time
pids=[]
for p in pathlib.Path('/proc').glob('[0-9]*'):
    try: args=(p/'cmdline').read_bytes().split(b'\\0')
    except OSError: continue
    if len(args)>1 and b'python' in args[0] and args[1].rsplit(b'/',1)[-1] in (b'hindsight-api',b'hindsight-worker'):
        pids.append(int(p.name))
if sys.argv[1]!='show':
    for pid in pids: os.kill(pid,getattr(signal,sys.argv[1]))
    time.sleep(1)
print(' '.join((pathlib.Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()[0] for pid in pids))
"""


class Failure(Exception):
    pass


def say(text):
    print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)


def need(condition, message):
    if not condition:
        raise Failure(message)


def run(*command, **options):
    """Return stdout; on failure report stderr without echoing the environment."""
    result = subprocess.run([str(part) for part in command], text=True, capture_output=True, **options)
    need(result.returncode == 0, f"{Path(str(command[0])).name} failed: {(result.stderr or result.stdout).strip()[-2000:]}")
    return result.stdout.strip()


def pairs(text):
    return {name: int(count) for name, count in (line.rsplit("|", 1) for line in text.splitlines())}


def listening(port):
    # Binding is the real question, but Docker's wildcard socket only shows when connecting.
    with socket.socket() as probe:
        probe.settimeout(1)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def http(url, body=None, headers=None, timeout=120):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **(headers or {})})
    # Keepalive events on an MCP stream reset the socket timeout, so limit the whole request too.
    signal.alarm(timeout)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.headers, response.read().decode()
    finally:
        signal.alarm(0)


class Mcp:
    """Just enough streamable HTTP to call the server's own MCP tools."""

    def __init__(self, url, key):
        self.url, self.next_id = url, 0
        self.headers = {"Accept": "application/json, text/event-stream"}
        if key:
            self.headers["Authorization"] = f"Bearer {key}"
        self.server = self.rpc("initialize", {
            "protocolVersion": "2025-06-18", "capabilities": {},
            "clientInfo": {"name": "hindsight-migration", "version": "1"},
        })["serverInfo"]
        http(self.url, {"jsonrpc": "2.0", "method": "notifications/initialized"}, self.headers)

    def rpc(self, method, params):
        self.next_id += 1
        headers, text = http(self.url, {"jsonrpc": "2.0", "id": self.next_id, "method": method, "params": params}, self.headers)
        if session := headers.get("mcp-session-id"):
            self.headers["mcp-session-id"] = session
        chunks = [line[5:] for line in text.splitlines() if line.startswith("data:")] or [text]
        for reply in (json.loads(chunk) for chunk in chunks if chunk.strip()):
            if reply.get("id") == self.next_id:
                need("result" in reply, f"MCP {method} failed: {reply.get('error')}")
                return reply["result"]
        raise Failure(f"MCP {method} returned no result")

    def tool(self, name, **arguments):
        result = self.rpc("tools/call", {"name": name, "arguments": arguments})
        text = "".join(part.get("text", "") for part in result["content"])
        need(not result.get("isError"), f"MCP tool {name} failed: {text[:500]}")
        return text


class Migration:
    def __init__(self, args):
        self.args = args
        self.state = args.state_dir.expanduser().resolve()
        self.env_file, self.ui_env_file = self.state / ".env", self.state / "dashboard.env"
        self.pg = {
            "PGHOST": os.environ.get("PGHOST", "127.0.0.1"),
            "PGPORT": os.environ.get("PGPORT", "5432"),
            "PGUSER": os.environ.get("PGUSER", getpass.getuser()),
        }
        self.pg_env = {**os.environ, **self.pg}
        quote = urllib.parse.quote
        # A password, if the server needs one, stays in ~/.pgpass.
        self.url = f"postgresql://{quote(self.pg['PGUSER'])}@{quote(self.pg['PGHOST'], safe='')}:{self.pg['PGPORT']}/{quote(args.database)}"
        self.frozen = self.stopped = self.created = False

    # Source and target access

    def inside(self, code, *arguments):
        return ["docker", "exec", "-i", self.args.container, "python3", "-c", code, *arguments]

    def source(self, sql):
        return run(*self.inside(CONTAINER_PG, "psql", "-XAt", "-v", "ON_ERROR_STOP=1"), input=sql)

    def target(self, sql, database=None):
        return run("psql", "-XAtw", "-v", "ON_ERROR_STOP=1", "-d", database or self.args.database, "-c", sql, env=self.pg_env)

    # Steps

    def preflight(self):
        args = self.args
        for tool in ("docker", "psql", "pg_restore", "vacuumdb", "uv", "node", "screen"):
            need(shutil.which(tool), f"{tool} is required")
        for binary in BINARIES:
            need((ROOT / "target/release" / binary).is_file(), "Build the binaries first: make agent")
        need((REFERENCE / "hindsight-control-plane/standalone/server.js").is_file(), "Build the dashboard first: make ui")
        info = json.loads(run("docker", "inspect", args.container))[0]
        need(info["State"]["Running"], f"Container {args.container} is not running")
        self.container_env = dict(item.split("=", 1) for item in info["Config"]["Env"])
        need(not self.container_env.get("HINDSIGHT_API_DATABASE_URL"), "The container uses an external database, not the embedded one")

        revision = self.source("SELECT version_num FROM public.alembic_version")
        versions = REFERENCE / "hindsight-api-slim/hindsight_api/alembic/versions"
        need(any(f'"{revision}"' in path.read_text() for path in versions.glob("*.py")),
             f"Alembic revision {revision} is newer than the pinned reference; nothing was changed")
        tenants = self.source("SELECT count(*) FROM pg_class c WHERE relname='alembic_version' AND relkind='r' AND relnamespace<>'public'::regnamespace")
        need(tenants == "0", "Only a single-tenant database in the public schema is supported")

        need(self.target("SELECT current_setting('server_version_num')::int/10000", "postgres") == "18", "Local PostgreSQL must be version 18")
        extensions = self.target("SELECT count(*) FROM pg_available_extensions WHERE name IN ('vector','pg_trgm','btree_gin')", "postgres")
        need(extensions == "3", "Local PostgreSQL needs pgvector, pg_trgm and btree_gin")
        name = args.database.replace("'", "''")
        need(self.target(f"SELECT count(*) FROM pg_database WHERE datname='{name}'", "postgres") == "0",
             f"Local database {args.database} already exists; choose another with --database")
        size = int(self.source("SELECT pg_database_size(current_database())"))
        self.state.mkdir(parents=True, exist_ok=True)
        need(shutil.disk_usage(self.state).free > 3 * size, "Not enough free disk space")
        need(not self.env_file.exists(), f"{self.env_file} already exists; choose another --state-dir")
        if args.rehearse:
            need(not listening(args.port) and not listening(args.ui_port), "Rehearsal ports are in use")
        say(f"Source: {size / 2**30:.1f} GiB, Alembic {revision}")

    def install(self):
        """Copy everything the services need, so they do not depend on this checkout."""
        say(f"Installing the server, dashboard and model runtime in {self.state}")
        (self.state / "bin").mkdir(exist_ok=True)
        for binary in BINARIES:
            shutil.copy2(ROOT / "target/release" / binary, self.state / "bin" / binary)
        shutil.copy2(__file__, self.state / "bin")
        shutil.copytree(REFERENCE / "hindsight-control-plane/standalone", self.state / "dashboard", symlinks=False, dirs_exist_ok=True)
        python = (REFERENCE / ".python-version").read_text().strip()
        run("uv", "sync", "--project", REFERENCE, "--frozen", "--package", "hindsight-api-slim", "--no-default-groups",
            "--no-dev", "--no-editable", "--python", python, env={**os.environ, "UV_PROJECT_ENVIRONMENT": str(self.state / "python")})
        run("uv", "pip", "install", "--target", self.state / "onnxruntime", "--no-deps", "--python", python, ONNXRUNTIME)
        run(sys.executable, ROOT / "scripts/fetch-text2date-model.py")

    def write_env(self):
        settings = {}
        for key, value in self.container_env.items():
            name = key.removeprefix("HINDSIGHT_API_")
            if name != key and name not in DROPPED:
                settings[key] = value.replace("host.docker.internal", "127.0.0.1")
        # Pin the reference defaults that decide whether stored vectors remain valid.
        settings.setdefault("HINDSIGHT_API_EMBEDDINGS_PROVIDER", "local")
        if settings["HINDSIGHT_API_EMBEDDINGS_PROVIDER"] == "local":
            settings.setdefault("HINDSIGHT_API_EMBEDDINGS_LOCAL_MODEL", "BAAI/bge-small-en-v1.5")
        # As in the container. On Apple Silicon the default is CoreML, which re-plans for every input
        # shape: one recall took minutes and 9 GB of memory.
        settings.setdefault("HINDSIGHT_API_EMBEDDINGS_LOCAL_FORCE_CPU", "true")
        settings.setdefault("HINDSIGHT_API_RERANKER_LOCAL_FORCE_CPU", "true")
        # Batches are padded to their longest passage and ONNX Runtime keeps its peak memory. With real
        # banks, 1 instead of 32 used 1.6 instead of 14.6 GiB and was faster. Scores do not depend on it.
        settings.setdefault("HINDSIGHT_API_RERANKER_LOCAL_BATCH_SIZE", "1")
        settings |= {
            "HINDSIGHT_API_DATABASE_URL": self.url,
            "HINDSIGHT_API_HOST": "127.0.0.1",
            "HINDSIGHT_API_PORT": str(self.args.port),
        }
        dashboard = {key: value for key, value in self.container_env.items() if key.startswith("HINDSIGHT_CP_")}
        dashboard |= {
            "HINDSIGHT_CP_DATAPLANE_API_URL": f"http://127.0.0.1:{self.args.port}",
            # Next.js redirects forever when bound by literal address, so pin the family instead.
            "HOSTNAME": "localhost",
            "PORT": str(self.args.ui_port),
        }
        for path, values in ((self.env_file, settings), (self.ui_env_file, dashboard)):
            for key, value in values.items():
                need("'" not in value and "\n" not in value, f"{key} cannot be written to an env file")
            path.write_text("".join(f"{key}='{value}'\n" for key, value in sorted(values.items())))
            path.chmod(0o600)
        say(f"Settings carried over: {', '.join(sorted(key.removeprefix('HINDSIGHT_API_') for key in settings))}")

    def signal_source(self, name):
        return run(*self.inside(CONTAINER_SIGNAL, name)).split()

    def freeze(self):
        say("Suspending the Python API; clients wait until the switch is complete")
        self.frozen = True
        states = self.signal_source("SIGSTOP")
        need(states and set(states) == {"T"}, f"Could not suspend the API (states: {states})")
        for _ in range(60):
            active = self.source("SELECT count(*) FROM pg_stat_activity WHERE datname=current_database() AND pid<>pg_backend_pid() AND state='active'")
            if active == "0":
                return
            time.sleep(1)
        raise Failure("Source queries did not finish")

    def dump(self):
        self.dump_file = self.state / f"{self.args.container}-{time.strftime('%Y%m%d-%H%M%S')}.dump"
        say(f"Dumping to {self.dump_file}")
        with self.dump_file.open("wb") as output:
            result = subprocess.run(self.inside(CONTAINER_PG, "pg_dump", "--format=custom", "--compress=1", "--no-owner", "--no-acl"),
                                    stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.PIPE)
        need(result.returncode == 0, f"pg_dump failed: {result.stderr.decode()[-2000:]}")
        self.dump_file.chmod(0o600)

        say("Reading the whole dump back")
        self.rows, table = {}, None
        reader = subprocess.Popen(["pg_restore", "--data-only", "--file=-", str(self.dump_file)], stdout=subprocess.PIPE)
        for line in reader.stdout:
            if table is None:
                if line.startswith(b"COPY ") and line.endswith(b" FROM stdin;\n"):
                    table = line.split(b" ", 2)[1].decode()
                    self.rows[table] = 0
            elif line == b"\\.\n":
                table = None
            else:
                self.rows[table] += 1
        need(reader.wait() == 0 and table is None and self.rows, "The dump is not readable")
        if not self.args.rehearse:
            need(pairs(self.source(COUNTS)) == self.rows, "The dump does not match the source row counts")
            need(set(self.signal_source("show")) == {"T"}, "The API resumed during the dump")
        say(f"Dump verified: {len(self.rows)} tables, {sum(self.rows.values()):,} rows, {self.dump_file.stat().st_size / 2**20:.0f} MiB")

    def stop_source(self):
        say(f"Stopping container {self.args.container}")
        self.stopped = True
        # PostgreSQL shuts down cleanly while the API is still suspended. The API can therefore
        # not acknowledge a queued write that is missing from the dump.
        run(*self.inside(CONTAINER_PG, "pg_ctl", "stop", "-m", "fast", "-w", "-t", "120"))
        run("docker", "stop", "--time", "5", self.args.container)
        for _ in range(30):
            if not listening(self.args.port) and not listening(self.args.ui_port):
                return
            time.sleep(1)
        raise Failure(f"Ports {self.args.port} and {self.args.ui_port} are still in use")

    def restore(self):
        say(f"Creating and populating local database {self.args.database}")
        identifier = '"' + self.args.database.replace('"', '""') + '"'
        self.target(f"CREATE DATABASE {identifier} TEMPLATE template0 ENCODING 'UTF8' LOCALE_PROVIDER builtin BUILTIN_LOCALE 'C.UTF-8' LOCALE 'C'", "postgres")
        self.created = True
        run("pg_restore", "--no-password", "--no-owner", "--no-acl", "--exit-on-error", "--jobs=4", "--dbname", self.args.database, self.dump_file,
            env={**self.pg_env, "PGOPTIONS": "-c maintenance_work_mem=1GB"})
        run("vacuumdb", "--no-password", "--analyze-only", "--jobs=4", self.args.database, env=self.pg_env)
        self.compare("restore")

    def compare(self, step):
        actual = pairs(self.target(COUNTS))
        wrong = {table: (count, actual.get(table)) for table, count in self.rows.items() if actual.get(table) != count}
        need(not wrong, f"Row counts differ after {step} (expected, found): {wrong}")
        say(f"Row counts match after {step}: {len(self.rows)} tables")

    def migrate(self):
        say("Applying the pinned Python migrations, then the Rust migrations")
        empty = self.state / "python"  # No .env here for the Python tool to pick up.
        run(self.state / "python/bin/hindsight-admin", "run-db-migration", cwd=empty, env={
            "PATH": os.environ["PATH"], "HOME": os.environ["HOME"],
            "HINDSIGHT_API_DATABASE_URL": self.url, "HINDSIGHT_API_MIGRATION_DATABASE_URL": self.url,
        })
        admin = self.state / "bin/hindsight-admin"
        run(admin, "run-db-migration", "--schema", "public", cwd=self.state)
        # Work claimed by the suspended Python worker would otherwise stay "processing" forever.
        run(admin, "decommission-workers", "--schema", "public", "--yes", cwd=self.state)
        self.compare("migration")
        alembic = self.target("SELECT version_num FROM alembic_version")
        ledger = self.target("SELECT count(*),bool_and(success) FROM _sqlx_migrations")
        say(f"Schema: Alembic {alembic}, Rust ledger {ledger}")

    def start(self):
        need(self.env_file.is_file(), f"No migrated installation in {self.state}")
        settings = dict(line.split("=", 1) for path in (self.env_file, self.ui_env_file) for line in path.read_text().splitlines())
        self.port, self.ui_port = (settings[key].strip("'") for key in ("HINDSIGHT_API_PORT", "PORT"))
        self.key = settings.get("HINDSIGHT_API_TENANT_API_KEY", "").strip("'")
        need(not listening(int(self.port)) and not listening(int(self.ui_port)), "The server or dashboard port is in use")
        library = next(iter(sorted((self.state / "onnxruntime").rglob("libonnxruntime.*"))), None)
        need(library, "ONNX Runtime library not found")
        self.launch("api", [self.state / "bin/hindsight-api"], {"ORT_DYLIB_PATH": str(library)})
        self.wait(f"http://127.0.0.1:{self.port}/health/ready", "api", 300)
        self.launch("ui", ["node", "--dns-result-order=ipv4first", f"--env-file={self.ui_env_file}", self.state / "dashboard/server.js"], {})
        self.wait(f"http://localhost:{self.ui_port}/dashboard", "ui", 60)

    def launch(self, name, command, extra):
        say(f"Starting {name} in screen session {self.session(name)}")
        # exec keeps the PID, so the recorded one is the service itself; output goes to the screen and the log.
        script = 'LC_ALL=C ps -p $$ -o pid=,lstart= > "$1"; log="$2"; shift 2; exec "$@" > >(tee -a "$log") 2>&1'
        environment = {key: value for key, value in os.environ.items() if not key.startswith("HINDSIGHT_")}
        run("screen", "-dmS", self.session(name), "bash", "-c", script, "bash", self.state / f"{name}.pid", self.state / f"{name}.log",
            *command, cwd=self.state, env={**environment, **extra})

    def session(self, name):
        default = Path("~/.local/share/hindsight-rs").expanduser().resolve()
        return SESSIONS[name] + ("" if self.state == default else f"-{self.state.name}")

    def wait(self, url, name, seconds):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            with contextlib.suppress(OSError):
                http(url, timeout=10)
                return
            time.sleep(1)
        raise Failure(f"{name} did not become ready; see {self.state / f'{name}.log'}")

    def stop(self):
        for name in ("ui", "api"):
            pid_file = self.state / f"{name}.pid"
            if not pid_file.is_file():
                continue
            # The start time guards against a reused PID. Next.js changes its command name.
            identity = pid_file.read_text()
            pid = int(identity.split()[0])
            for attempt in range(90):
                current = subprocess.run(["ps", "-p", str(pid), "-o", "pid=,lstart="], text=True, capture_output=True,
                                         env={**os.environ, "LC_ALL": "C"}).stdout
                if current != identity:
                    pid_file.unlink()
                    say(f"{name} stopped")
                    break
                # A server busy in model inference can outlast its grace period and would keep the port.
                if attempt in (0, 60):
                    os.kill(pid, signal.SIGKILL if attempt else signal.SIGTERM)
                time.sleep(1)
            else:
                raise Failure(f"{name} (PID {pid}) did not stop")

    def verify(self):
        say("Checking the Rust server through its MCP endpoint")
        mcp = Mcp(f"http://127.0.0.1:{self.port}/mcp/", self.key)
        tools = {tool["name"] for tool in mcp.rpc("tools/list", {})["tools"]}
        need({"list_banks", "recall"} <= tools, "The MCP server does not offer list_banks and recall")
        banks = int(self.target("SELECT count(*) FROM banks"))
        listing = json.loads(mcp.tool("list_banks"))
        listed = len(listing["banks"])
        need(listing.get("total", listed) == banks or listed == banks, f"MCP lists {listed} of {banks} banks")
        say(f"MCP: {mcp.server['name']} {mcp.server['version']}, {len(tools)} tools, {listed} banks listed, {banks} in the database")
        # Recalling a stored fact by its own words fails if vectors and embedder disagree.
        samples = json.loads(self.target("""SELECT json_agg(s) FROM (SELECT b.bank_id,b.units,
            (SELECT text FROM memory_units m WHERE m.bank_id=b.bank_id AND fact_type='world' AND length(text) BETWEEN 60 AND 300 ORDER BY id LIMIT 1) AS text
            FROM (SELECT bank_id,count(*) units FROM memory_units GROUP BY 1 ORDER BY 2 DESC LIMIT 5) b) s WHERE text IS NOT NULL"""))
        for sample in samples:
            started = time.monotonic()
            found = json.loads(mcp.tool("recall", bank_id=sample["bank_id"], query=sample["text"]))
            texts = [item["text"] for item in found["results"]]
            need(sample["text"] in texts, f"Recall in {sample['bank_id']} did not return a stored fact")
            say(f"MCP recall in {sample['bank_id']} ({sample['units']:,} memories): stored fact at rank {texts.index(sample['text']) + 1} "
                f"of {len(texts)}, {time.monotonic() - started:.1f}s")
        page = http(f"http://localhost:{self.ui_port}/dashboard")[1]
        need("<html" in page, "The dashboard did not return a page")

    def warn_llm(self):
        values = dict(line.split("=", 1) for line in self.env_file.read_text().splitlines())
        url = urllib.parse.urlsplit(values.get("HINDSIGHT_API_LLM_BASE_URL", "''").strip("'"))
        if url.hostname in ("127.0.0.1", "localhost") and not listening(url.port or 80):
            say(f"WARNING: no language model answers on {url.hostname}:{url.port}. Recall works; retain, reflect and page refreshes fail until it runs.")

    def migrate_all(self):
        # Nothing to undo yet, and an earlier migration may be running from the same directory.
        self.preflight()
        try:
            self.install()
            self.write_env()
            if not self.args.rehearse:
                self.freeze()
            self.dump()
            if not self.args.rehearse:
                self.stop_source()
            self.restore()
            self.migrate()
            self.start()
            self.verify()
        except BaseException:
            self.recover()
            raise
        self.warn_llm()
        dashboard = f"http://localhost:{self.args.ui_port}"
        if not self.args.no_browser:
            opener = shutil.which("open") or shutil.which("xdg-open")
            if opener:
                run(opener, dashboard)
        script = f"{self.state / 'bin' / Path(__file__).name} --state-dir {self.state}"
        print(f"""
Done.
  Dashboard  {dashboard}
  API, MCP   http://127.0.0.1:{self.args.port}  http://127.0.0.1:{self.args.port}/mcp/
  Logs       tail -f {self.state}/api.log    (live: screen -r {self.session('api')}, leave with Ctrl-A D)
  Stop       {script} stop
  Start      {script} start
  Dump       {self.dump_file}
  Settings   {self.env_file}
  Roll back  {script} stop && docker start {self.args.container}
             (writes made to the Rust server since the switch stay in the local database only)""")

    def recover(self):
        """Leave the user with the server they had."""
        with contextlib.suppress(Exception):
            self.stop()
        if self.stopped:
            say(f"Failed after stopping the container; starting {self.args.container} again")
            # It may still be running if stopping itself failed, with its database already down.
            subprocess.run(["docker", "stop", "--time", "5", self.args.container], capture_output=True)
            started = subprocess.run(["docker", "start", self.args.container], capture_output=True).returncode == 0
            say("Container started" if started else f"Could not start it; run: docker start {self.args.container}")
        elif self.frozen:
            say("Resuming the Python API")
            self.signal_source("SIGCONT")
        if self.created:
            say(f"The incomplete local database was kept. To retry: dropdb {self.args.database}")
        if self.env_file.exists():
            say(f"Before retrying, remove {self.env_file}")


def expired(*_):
    raise TimeoutError("request timed out")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", nargs="?", choices=("migrate", "start", "stop"), default="migrate")
    parser.add_argument("--container", default="hindsight")
    parser.add_argument("--database", default="hindsight", help="local database to create")
    parser.add_argument("--state-dir", type=Path, default=Path("~/.local/share/hindsight-rs"))
    parser.add_argument("--port", type=int, default=8888)
    parser.add_argument("--ui-port", type=int, default=9999)
    parser.add_argument("--rehearse", action="store_true", help="leave the container running and untouched")
    parser.add_argument("--no-browser", action="store_true")
    migration = Migration(parser.parse_args())
    os.umask(0o077)
    signal.signal(signal.SIGALRM, expired)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:
        {"migrate": migration.migrate_all, "start": migration.start, "stop": migration.stop}[migration.args.command]()
    except Failure as error:
        sys.exit(f"FAILED: {error}")


if __name__ == "__main__":
    main()

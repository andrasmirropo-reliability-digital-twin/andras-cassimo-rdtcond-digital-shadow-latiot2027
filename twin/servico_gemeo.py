#!/usr/bin/env python3
"""Serviço do gêmeo digital RDT-Cond (borda ou nuvem).

  gêmeo físico (ESP32 ou emulador) --MQTT--> [rdtcond/<DUT>/telemetria]
        └─> motor do gêmeo (EKF + modelo nominal + hazard) ─> SQLite + CSV (rastreabilidade)
                                                           ─> MQTT [rdtcond/<DUT>/gemeo] (1 Hz) e estado retido
                                                           ─> painel web em tempo real (HTTP + SSE)
  painel ─> POST /api/comando ─> MQTT [rdtcond/<DUT>/comando] (marcador de etapa, run, nota) ─> ESP32

Uso:  python twin/servico_gemeo.py --config twin/config_gemeo.yaml
Somente biblioteca padrão + numpy/pandas/scipy/pyyaml (as mesmas do pacote).
"""
from __future__ import annotations
import argparse, csv, json, math, os, queue, sqlite3, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import yaml
from mqtt_min import MQTTClient
import motor_gemeo as mg

COLS = ["run_id", "t_s", "stage", "seq", "recv_unix", "lat_ms", "ligado",
        "vin_v", "iin_a", "vout_v", "iout_a", "tamb_c", "tcase_c", "tcase_diode_c",
        "tcase_est_c", "tcase_sd", "tcase_pred_c", "tcase_ol_c", "tj_est_c", "tj_sd", "tjd_est_c",
        "pq_est_w", "pd_est_w", "p_med_w", "p_mod_w",
        "rds_on_est_ohm", "rds_sd", "dcr_est_ohm", "dcr_sd", "esr_est_ohm", "esr_sd", "k_theta_est", "k_theta_sd",
        "innovation_w", "nis", "nis_medio", "p_pd",
        "lambda_sys_h", "hr", "r_h", "lam_mosfet", "lam_diode", "lam_inductor", "lam_capacitor",
        *mg.CANAIS_AMPLIADA]
# ordem das colunas do vetor de amostra na mensagem de telemetria (firmware, ponte e emulador); vl_mv só existe com o
# firmware 1.3.0 e o INA228 nº3 (configuração ampliada) — mensagens de 8 posições continuam válidas
MSG_COLS = ["t_ms", "vin_v", "iin_a", "vout_v", "iout_a", "tamb_c", "tcase_c", "tcase_diode_c", "vl_mv"]
RAW_COLS = ["source_type", "dataset_id", "run_id", "split", "timestamp_s", "stage", *MSG_COLS[1:],
            "quality_flag", "is_ground_truth"]


def _clean(v):
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


class Servico:
    def __init__(self, cfg: dict):
        self.cfg = cfg; self.dut = cfg.get("dut_id", "DUT01")
        pfx = cfg.get("mqtt", {}).get("prefixo", "rdtcond")
        self.t_tel, self.t_gem = f"{pfx}/{self.dut}/telemetria", f"{pfx}/{self.dut}/gemeo"
        self.t_cmd, self.t_est = f"{pfx}/{self.dut}/comando", f"{pfx}/{self.dut}/gemeo/estado"
        self.t_osc = f"{pfx}/{self.dut}/osc/medidas"          # Hantek (edge_bancada): ripple de V_out na config. ampliada
        self.rip = None                                       # último ripple ainda não assimilado (usado uma vez só)
        self.motor = mg.criar_motor(cfg)
        self.cols = list(getattr(self.motor, "COLS", COLS))
        st = cfg.get("armazenamento", {})
        self.dir = mg.ROOT / st.get("csv_dir", "data/experimental/twin"); self.dir.mkdir(parents=True, exist_ok=True)
        self.db_path = mg.ROOT / st.get("sqlite", "data/experimental/twin/gemeo.sqlite")
        # E10 (dias a 10 Hz): o EKF processa todas as amostras, mas só 1 de cada N é gravada (N = 10 → 1 Hz)
        self.gravar_cada = max(1, int(st.get("gravar_cada", 1)))
        self.q: queue.Queue = queue.Queue()
        self.pub_dt = 1.0 / float(cfg.get("motor", {}).get("publicar_hz", 1.0))
        self.hist: list[dict] = []; self.hist_max = int(cfg.get("http", {}).get("historico_max", 3600))
        self.estado: dict = {}; self.sse: list[queue.Queue] = []; self.lock = threading.Lock()
        self.run = None; self.fw = ""; self.seq_prev = None; self.n_msg = 0; self.n_perdidos = 0
        self.t_pub = -1e9; self.lat_ms = float("nan"); self.proc_ms = float("nan"); self.eventos: list[dict] = []
        self.fh_g = self.fh_r = None; self.n_amostras = 0; self.stage = ""
        self.mqtt = None

    # ------------------------------------------------------------------ armazenamento
    def _db(self):
        db = sqlite3.connect(self.db_path, check_same_thread=False)
        db.execute(f"CREATE TABLE IF NOT EXISTS amostras ({', '.join(c + (' TEXT' if c in ('run_id', 'stage') else ' REAL') for c in self.cols)})")
        existentes = {r[1] for r in db.execute("PRAGMA table_info(amostras)")}
        for c in self.cols:                                   # banco criado por versão anterior: acrescenta as colunas novas
            if c not in existentes:
                db.execute(f"ALTER TABLE amostras ADD COLUMN {c} {'TEXT' if c in ('run_id', 'stage') else 'REAL'}")
        db.execute("CREATE INDEX IF NOT EXISTS ix_amostras ON amostras(run_id, t_s)")
        db.execute("CREATE TABLE IF NOT EXISTS eventos (run_id TEXT, t_s REAL, recv_unix REAL, tipo TEXT, texto TEXT)")
        db.execute("CREATE TABLE IF NOT EXISTS runs (run_id TEXT PRIMARY KEY, dut TEXT, fw TEXT, inicio_unix REAL)")
        return db

    def _novo_run(self, run_id: str, fw: str):
        for fh in (self.fh_g, self.fh_r):
            if fh:
                fh[0].close()
        self.run, self.fw = run_id, fw; self.motor.reset(run_id)
        self.seq_prev = None; self.n_msg = self.n_perdidos = 0; self.t_pub = -1e9; self.n_amostras = 0
        with self.lock:
            self.hist = []; self.eventos = []
        def opener(nome, cols):
            p = self.dir / f"{run_id}_{nome}.csv"
            if p.exists():                                    # arquivo de versão anterior com outras colunas: não mistura
                with open(p, encoding="utf-8") as _f0:           # só as 3 primeiras linhas (read_text carregava o CSV inteiro: centenas de MB depois de dias a 10 Hz -> OOM no Raspberry ao reiniciar o servico)
                    cab = [l.rstrip("\r\n") for l in (_f0.readline() for _ in range(3)) if l and not l.startswith("#")][:1]
                if cab and cab[0] != ",".join(cols):
                    k = 2
                    while (self.dir / f"{run_id}_{nome}_v{k}.csv").exists():
                        k += 1
                    p = self.dir / f"{run_id}_{nome}_v{k}.csv"
            novo = not p.exists()
            f = open(p, "a", newline="", encoding="utf-8"); w = csv.writer(f)
            if novo:
                if nome == "telemetria_recebida":
                    f.write(f"# fw={fw}; dut={self.dut}; capturado pelo servico do gemeo (copia; o bruto oficial e o da ponte serial/ESP32)\n")
                w.writerow(cols)
            return f, w
        self.fh_g = opener("gemeo", self.cols); self.fh_r = opener("telemetria_recebida", RAW_COLS)
        self.db.execute("INSERT OR IGNORE INTO runs VALUES (?,?,?,?)", (run_id, self.dut, fw, time.time()))
        self.db.commit()
        self._evento("run", f"início do run {run_id} (fw {fw})", 0.0)

    def _evento(self, tipo, texto, t_s=None):
        ev = {"run_id": self.run, "t_s": t_s if t_s is not None else (self.motor.t_prev or 0.0),
              "recv_unix": time.time(), "tipo": tipo, "texto": texto}
        self.db.execute("INSERT INTO eventos VALUES (?,?,?,?,?)", tuple(ev.values())); self.db.commit()
        with self.lock:
            self.eventos.append(ev); self.eventos = self.eventos[-50:]

    # ------------------------------------------------------------------ fluxo de mensagens
    def on_message(self, topic: str, payload: bytes):
        self.q.put((time.time(), topic, payload))

    def _processar(self, recv: float, m: dict):
        run = str(m.get("run") or "SEM_RUN")
        if run != self.run:
            self._novo_run(run, str(m.get("fw", "")))
        seq = m.get("seq")
        if seq is not None:
            if self.seq_prev is not None and seq > self.seq_prev + 1:
                self.n_perdidos += seq - self.seq_prev - 1
            self.seq_prev = seq if self.seq_prev is None else max(seq, self.seq_prev)
        self.n_msg += 1
        stage = str(m.get("stage", ""))
        if stage != self.stage:
            self._evento("etapa", stage, (m["a"][0][0] / 1000.0) if m.get("a") else None); self.stage = stage
        a = m.get("a", []); t0_ms = a[0][0] if a else 0; tu = m.get("t_unix_ms") or 0
        linhas_g, linhas_r = [], []
        tp = time.perf_counter()
        for s in a:
            u = dict(zip(MSG_COLS, s)); t_s = u["t_ms"] / 1000.0
            if self.rip is not None:                           # medida nova do Hantek: entra uma vez, na amostra seguinte
                u["ripple_vpp_v"] = self.rip; self.rip = None
            o = self.motor.processar(t_s, u, stage)
            if o is None:
                continue
            lat = (recv * 1000.0 - (tu + (u["t_ms"] - t0_ms))) if tu else float("nan")
            o.update({"seq": seq, "recv_unix": recv, "lat_ms": lat})
            self.n_amostras += 1
            if (self.n_amostras - 1) % self.gravar_cada == 0:
                linhas_g.append([_clean(o.get(c, float("nan"))) for c in self.cols])
                falta = any(u.get(c) is None for c in MSG_COLS[1:7])
                linhas_r.append(["experimental", "BENCH_v1", run, "external", t_s, stage]
                                + [u.get(c) if u.get(c) is not None else "" for c in MSG_COLS[1:]]
                                + ["invalid" if falta else "ok", False])
            if t_s - self.t_pub >= self.pub_dt - 1e-9:
                self.t_pub = t_s; self.lat_ms = lat
                self.proc_ms = (time.perf_counter() - tp) * 1000.0 / max(len(linhas_g), 1)
                self._publicar(o)
        if linhas_g:
            self.db.executemany(f"INSERT INTO amostras VALUES ({','.join('?' * len(self.cols))})", linhas_g); self.db.commit()
            self.fh_g[1].writerows(linhas_g); self.fh_r[1].writerows(linhas_r)
            self.fh_g[0].flush(); self.fh_r[0].flush()

    def _publicar(self, o: dict):
        lo, hi = self.motor.hr_ic95(o) if o.get("ligado") else (float("nan"), float("nan"))
        esperado = self.n_msg + self.n_perdidos
        diag = {"latencia_ms": self.lat_ms, "proc_ms_por_amostra": self.proc_ms,
                "perda_pct": 100.0 * self.n_perdidos / esperado if esperado else 0.0,
                "mensagens": self.n_msg, "amostras": self.n_amostras, "fila": self.q.qsize()}
        lam = {k: o.get(f"lam_{k}", float("nan")) for k in getattr(self.motor, "COMPONENTES", ("mosfet", "diode", "inductor", "capacitor"))}
        tot = sum(v for v in lam.values() if math.isfinite(v)) or float("nan")
        st = {"dut": self.dut, "run": self.run, "fw": self.fw, "stage": o.get("stage"), "t_s": o["t_s"],
              "recv_unix": o.get("recv_unix"), "ligado": o.get("ligado"),
              "med": {k: o.get(k) for k in ("vin_v", "iin_a", "vout_v", "iout_a", "tamb_c", "tcase_c", "tcase_diode_c", "p_med_w",
                                            *mg.CANAIS_AMPLIADA)},
              "est": {k: o.get(k) for k in ("tcase_est_c", "tcase_sd", "tcase_pred_c", "tj_est_c", "tj_sd", "tjd_est_c",
                                            "pq_est_w", "rds_on_est_ohm", "rds_sd", "dcr_est_ohm", "dcr_sd",
                                            "esr_est_ohm", "esr_sd", "k_theta_est", "k_theta_sd", "innovation_w", "nis", "nis_medio")
                     + tuple(getattr(self.motor, "EST_KEYS", ()))},
              "mod": {"tcase_ol_c": o.get("tcase_ol_c"), "p_mod_w": o.get("p_mod_w")},
              "haz": {"lambda_sys_h": o.get("lambda_sys_h"), "hr": o.get("hr"), "hr_lo": lo, "hr_hi": hi,
                      "r_h": o.get("r_h"), "H_h": self.motor.H, "lam": lam, "lam_ref_h": self.motor.lam_ref,
                      "fatores": o.get("fatores"),
                      "frac": {k: (v / tot if math.isfinite(v) and math.isfinite(tot) else None) for k, v in lam.items()}},
              "nominal": (self.motor.nominal() if hasattr(self.motor, "nominal")
                          else {"rds_on_ohm": mg.rm.RDS_CARD, "dcr_ohm": mg.rdt.DCR0, "esr_ohm": mg.rdt.ESR0}),
              "perfil": self.cfg.get("perfil", "universal"),
              "diag": diag}
        st["alarmes"] = self.motor.alarmes(o, diag)
        st = json.loads(json.dumps(st, default=float).replace("NaN", "null").replace("Infinity", "null"))
        with self.lock:
            self.estado = st; self.hist.append(st)
            if len(self.hist) > self.hist_max:
                self.hist = self.hist[-self.hist_max:]
            for qq in list(self.sse):
                try:
                    qq.put_nowait(st)
                except queue.Full:
                    pass
        if self.mqtt is not None and self.cfg.get("modo", "completo") != "visualizador":
            body = json.dumps(st)
            self.mqtt.publish(self.t_gem, body, qos=0)
            self.mqtt.publish(self.t_est, body, qos=1, retain=True)

    def _osc(self, m: dict):
        """Medidas do Hantek publicadas pela borda; só o ripple de V_out (modo ampliado do osciloscópio) vai ao EKF."""
        med = {k: (x.get("valor") if isinstance(x, dict) else x) for k, x in (m.get("medidas") or {}).items()}
        if self.run:                                          # registro: <run>_osc.csv (uma linha por leitura do Hantek)
            p = self.dir / f"{self.run}_osc.csv"; novo = not p.exists()
            with open(p, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if novo:
                    w.writerow(["t_unix", "modo", "medida", "valor"])
                for k, x in med.items():
                    w.writerow([m.get("t_unix"), m.get("modo"), k, x])
        v = med.get("ripple_vpp_v")
        if isinstance(v, (int, float)) and math.isfinite(v) and v > 0:
            self.rip = float(v)

    def on_estado(self, topic: str, payload: bytes):
        """Modo visualizador (nuvem): recebe o estado já calculado pelo gêmeo da borda e o serve no painel."""
        try:
            st = json.loads(payload.decode("utf-8"))
        except Exception:
            return
        with self.lock:
            if self.estado and st.get("run") != self.estado.get("run"):
                self.hist = []
            self.estado = st; self.hist.append(st); self.run = st.get("run")
            if len(self.hist) > self.hist_max:
                self.hist = self.hist[-self.hist_max:]
            for qq in list(self.sse):
                try:
                    qq.put_nowait(st)
                except queue.Full:
                    pass

    def comando(self, cmd: str, valor):
        msg = json.dumps({"cmd": cmd, "valor": valor, "t_unix_ms": int(time.time() * 1000)})
        ok = self.mqtt.publish(self.t_cmd, msg, qos=1) if (self.mqtt is not None and cmd != "nota") else True
        self._evento_externo(cmd, valor)
        return ok

    def _evento_externo(self, cmd, valor):
        # eventos do painel são gravados pela thread do worker para não disputar o SQLite
        def f():
            self._evento(f"cmd_{cmd}", str(valor))
        self.q.put((time.time(), "__fn__", f))


# ---------------------------------------------------------------------- servidor HTTP do painel
def make_handler(sv: Servico, token: str):
    html_path = HERE / "dashboard" / "index.html"

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _auth(self, qs) -> bool:
            if not token:
                return True
            if qs.get("token", [""])[0] == token or self.headers.get("X-Token") == token:
                return True
            self._send(401, b"token invalido", "text/plain"); return False

        def _send(self, code, body: bytes, ctype="application/json"):
            self.send_response(code); self.send_header("Content-Type", ctype + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body))); self.send_header("Cache-Control", "no-store")
            self.end_headers(); self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path); qs = parse_qs(u.query)
            if not self._auth(qs):
                return
            if u.path in ("/", "/index.html"):
                return self._send(200, html_path.read_bytes(), "text/html")
            if u.path == "/api/estado":
                with sv.lock:
                    return self._send(200, json.dumps(sv.estado).encode())
            if u.path == "/api/historico":
                with sv.lock:
                    return self._send(200, json.dumps({"hist": sv.hist, "eventos": sv.eventos}).encode())
            if u.path == "/api/runs":
                db = sqlite3.connect(sv.db_path)
                rows = db.execute("SELECT r.run_id, r.dut, r.fw, r.inicio_unix, COUNT(a.t_s) FROM runs r "
                                  "LEFT JOIN amostras a ON a.run_id = r.run_id GROUP BY r.run_id").fetchall()
                return self._send(200, json.dumps(rows).encode())
            if u.path == "/api/exportar":
                run = qs.get("run", [sv.run or ""])[0]
                p = sv.dir / f"{Path(run).name}_gemeo.csv"
                if p.exists():
                    return self._send(200, p.read_bytes(), "text/csv")
                return self._send(404, b"run inexistente", "text/plain")
            if u.path == "/api/eventos":
                qq: queue.Queue = queue.Queue(maxsize=200)
                with sv.lock:
                    sv.sse.append(qq)
                self.send_response(200); self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store"); self.send_header("Connection", "keep-alive"); self.end_headers()
                try:
                    while True:
                        try:
                            st = qq.get(timeout=15); self.wfile.write(f"data: {json.dumps(st)}\n\n".encode())
                        except queue.Empty:
                            self.wfile.write(b": ping\n\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    with sv.lock:
                        if qq in sv.sse:
                            sv.sse.remove(qq)
                return
            self._send(404, b"nao encontrado", "text/plain")

        def do_POST(self):
            u = urlparse(self.path); qs = parse_qs(u.query)
            if not self._auth(qs):
                return
            n = int(self.headers.get("Content-Length", 0)); body = self.rfile.read(n) if n else b"{}"
            if u.path == "/api/comando":
                try:
                    d = json.loads(body); cmd = str(d["cmd"]); assert cmd in ("etapa", "run", "nota", "gravar")
                except Exception:
                    return self._send(400, b'{"ok": false}')
                ok = sv.comando(cmd, d.get("valor"))
                return self._send(200, json.dumps({"ok": bool(ok)}).encode())
            self._send(404, b"nao encontrado", "text/plain")
    return H


def iniciar(cfg: dict, com_http=True):
    os.chdir(mg.ROOT)
    sv = Servico(cfg)
    def worker():
        sv.db = sv._db()
        while True:
            recv, topic, payload = sv.q.get()
            try:
                if topic == "__fn__":
                    payload()
                elif topic == sv.t_osc:
                    sv._osc(json.loads(payload.decode("utf-8")))
                elif topic is not None:
                    sv._processar(recv, json.loads(payload.decode("utf-8")))
            except Exception as e:
                print(f"[gemeo] mensagem descartada: {type(e).__name__}: {e}")
            sv.q.task_done()
    threading.Thread(target=worker, daemon=True, name="motor").start()
    mq = cfg.get("mqtt", {})
    sv.mqtt = MQTTClient(mq.get("client_id", f"rdtcond-gemeo-{sv.dut}"), mq.get("host", "127.0.0.1"),
                         int(mq.get("port", 1883)), tls=bool(mq.get("tls", False)), ca=mq.get("ca"),
                         cert=mq.get("cert"), key=mq.get("key"), username=mq.get("usuario"), password=mq.get("senha"))
    modo = cfg.get("modo", "completo")
    if modo == "visualizador":      # nuvem no modo padrão: a inferência roda na borda
        sv.mqtt.on_message = sv.on_estado; topico = sv.t_gem; sv.mqtt.subscribe(topico, 0)
    else:                           # completo: motor do gêmeo neste processo
        sv.mqtt.on_message = sv.on_message; topico = sv.t_tel; sv.mqtt.subscribe(topico, 1); sv.mqtt.subscribe(sv.t_osc, 0)
    sv.mqtt.connect()
    print(f"[gemeo] modo {modo}; MQTT {mq.get('host')}:{mq.get('port')} — assinando {topico}")
    http = None
    if com_http:
        hc = cfg.get("http", {})
        http = ThreadingHTTPServer((hc.get("host", "0.0.0.0"), int(hc.get("port", 8080))), make_handler(sv, hc.get("token", "")))
        http.daemon_threads = True
        threading.Thread(target=http.serve_forever, daemon=True, name="http").start()
        print(f"[gemeo] painel em http://localhost:{hc.get('port', 8080)}/")
    return sv, http


def main():
    ap = argparse.ArgumentParser(description="Serviço do gêmeo digital RDT-Cond")
    ap.add_argument("--config", default=str(HERE / "config_gemeo.yaml"))
    ap.add_argument("--perfil", default=None, help="universal | modulo300 (padrão: o campo perfil do config)")
    a = ap.parse_args()
    cfg = mg.aplicar_perfil(yaml.safe_load(Path(a.config).read_text(encoding="utf-8")), a.perfil)
    iniciar(cfg)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("[gemeo] encerrado")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Ponte serial → MQTT do gêmeo físico (Roteiro E09/E10 rev5 e Procedimento de aquisição de dados, 2026-11-11).

O ESP32 fica ligado ao computador Edge (notebook ou Raspberry Pi) por USB e envia uma linha por amostra a 10 Hz.
A ponte:
  1. grava o CSV BRUTO oficial (Procedimento, Seção 9), com rotação diária à meia-noite local (Seção 18):
       <prefixo>_<AAAAMMDD do início>_run<NN>_day<NN>_raw.csv
     host_time_iso em UTC ISO 8601 com "Z" (Seção 8); o cabeçalho do firmware vai em linhas de comentário "#";
  2. ao fechar cada arquivo diário, registra tamanho, SHA-256, nº de linhas e timestamps inicial e final em
     <dir>/raw_files.csv e, com --dir-backup, copia o arquivo para um segundo local e confere o hash (Seção 19);
  3. marca quality_flag com os códigos da Seção 12 ("OK" ou a concatenação, com ";", de STALE_TAMB,
     TCASE_SENSOR_FAULT, INA228_1_FAULT, INA228_2_FAULT, SERIAL_GAP, ESP32_RESET, OUT_OF_RANGE). Nada é corrigido:
     canal com falha fica vazio; Tamb retido vem com tamb_age_ms (aquisição multirate, Seção 3);
  6. registra eventos em <dir>/event_log.csv (Seção 20): início e fim da ponte, arquivos abertos e fechados,
     mudança de fase, reinício do ESP32, perda de quadros ou da porta serial, início e fim de falha de sensor e as
     notas do operador (painel ou --evento);
  7. escreve <dir>/<run_id>_run_manifest.json (Seção 27) na abertura do run e o atualiza a cada arquivo fechado;
  4. publica a telemetria no broker em lotes (mesmo formato do firmware Wi-Fi) para o serviço do gêmeo;
  5. repassa ao ESP32 os comandos do painel (fase) e grava as notas do painel na coluna note.
Sem Wi-Fi no caminho de aquisição: perdas de rede não afetam o arquivo bruto. O bruto nunca é sobrescrito.

Uso (bancada):
  python3 twin/ponte_serial.py --porta /dev/ttyUSB0 --run E09_BASELINE_R01 --prefixo-arquivo E09CONT
  python3 twin/ponte_serial.py --porta /dev/ttyUSB0 --run E10_LONG_R01 --prefixo-arquivo E10LONG --fase LONGRUN
  Evento do operador (com ou sem a ponte rodando; vai para event_log.csv e, com a ponte, também para a coluna note):
  python3 twin/ponte_serial.py --evento AMBIENTE --run E10_LONG_R01 --descricao "ar-condicionado desligado" \
          --acao "nenhuma" --impacto "Tamb sobe; dado preservado"
  (Windows: --porta COM5.  Teste sem ESP32: --entrada linhas.txt --t0-iso 2026-10-10T08:00:00, em que o
   horário do host é reconstruído a partir de esp32_ms.)
Requer pyserial só para --porta (pip install pyserial).
"""
from __future__ import annotations
import argparse, csv, getpass, hashlib, json, re, shutil, sys, threading, time
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from mqtt_min import MQTTClient

RAW_COLS = ["host_time_iso", "esp32_ms", "sample_seq", "run_id", "phase", "vin_v", "iin_a", "vout_v", "iout_a",
            "tcase_c", "tamb_c", "tamb_age_ms", "quality_flag", "note", "tcase_age_ms"]
# os 14 primeiros são o mínimo da Seção 9 do Procedimento, na mesma ordem; tcase_age_ms (opcional, Seção 3) vem depois
# de note. Configuração ampliada: a coluna vl_mv (⟨V_L⟩ do INA228 nº3) entra no fim, só quando o firmware diz que
# o sensor existe. Os leitores (scripts/16_bench_analysis.py) usam os nomes das colunas, nunca a posição.
_PAT = r"\d{1,2}(\.\d)?:\d{1,5}(~\d{1,2}(\.\d)?@\d{1,4})?"        # patamar SP:min, com ciclo opcional ~LO@periodo_min (fw 1.9.1)
FORNO_CMD = re.compile(r"INICIAR( \d{1,6})?|PARAR|ZERAR|REARMAR|TESTE \d{1,2}(\.\d)?"
                       r"|PERFIL " + _PAT + r"(," + _PAT + r"){0,7}"
                       r"|CFG (PADRAO|[a-z_]{3,24}=\d{1,4}(\.\d{1,2})?)")        # fw 1.10.0: parâmetros da lógica do forno (nome=valor, limites validados de novo no ESP32)
HANTEK_CMD = re.compile(r"CORTAR|LIGAR|CICLO \d{1,2}")                  # fw 1.11.0: energia do Hantek pelo relé (o ESP32 valida de novo: só com Vin baixo)
EXTRA_COLS = ["t_sala_c", "ur_sala_pct", "forno_sp_c", "forno_res", "forno_vent"]   # doutorado: ambiente real e estado do forno por amostra
FORNO_SEM_EVENTO = ("PERIODICO", "RESISTENCIA_LIGADA", "VENTILADOR_LIGADO", "RESISTENCIA_DESLIGADA", "VENTILADOR_DESLIGADO", "CICLO_ALTO", "CICLO_BAIXO")      # só vão para o painel, não para o diário
FASES = ("OFF_BASELINE", "STARTUP", "LONGRUN", "SHUTDOWN", "COOLDOWN", "EVENT")   # Procedimento, Seção 11
PERIODO_MS = 100
TAMB_IDADE_MAX_MS = 2500        # DS18B20 a 1 Hz (12 bits, 750 ms): acima disso o Tamb retido é STALE_TAMB
# faixas físicas plausíveis da bancada DUT01 (48 V, 228 Ω, RD6018 limitada em 0,5 A): fora delas → OUT_OF_RANGE
FAIXAS = {"vin_v": (-1.0, 65.0), "iin_a": (-0.2, 2.0), "vout_v": (-1.0, 65.0), "iout_a": (-0.2, 2.0),
          "tcase_c": (-10.0, 150.0), "tamb_c": (-10.0, 60.0)}
IMPACTO = {"STALE_TAMB": "tamb_c retém o último valor válido (ou fica vazio); idade em tamb_age_ms; nada corrigido",
           "TCASE_SENSOR_FAULT": "tcase_c vazio enquanto durar a falha; nada substituído",
           "INA228_1_FAULT": "vin_v/iin_a vazios enquanto durar a falha", "INA228_2_FAULT": "vout_v/iout_a vazios enquanto durar a falha",
           "OUT_OF_RANGE": "valor gravado como lido e marcado; excluído da análise"}
EVENT_COLS = ["host_time_iso", "run_id", "event_type", "description", "action", "impact_on_data"]
# nomes da linha D: firmware 1.4.0 (15 campos) e 1.3.x/1.2.x (11 ou 12 campos), quando falta a linha #colunas
COL_14 = ["D", "seq", "esp32_ms", "stage", "vin_v", "iin_a", "vout_v", "iout_a", "tamb_c", "tcase_c", "tcase_diode_c",
          "vl_mv", "tamb_age_ms", "tcase_age_ms", "tc_fault"]
COL_13 = ["D", "seq", "t_ms", "stage", "vin_v", "iin_a", "vout_v", "iout_a", "tamb_c", "tcase_c", "tcase_diode_c", "vl_mv"]


def iso_utc(t: datetime) -> str:
    """ISO 8601 em UTC com milissegundos e "Z" (Procedimento, Seção 8). Horário ingênuo (replay) é tomado como UTC."""
    if t.tzinfo is not None:
        t = t.astimezone(timezone.utc).replace(tzinfo=None)
    return t.isoformat(timespec="milliseconds") + "Z"


def agora_utc() -> datetime:
    return datetime.now(timezone.utc)


def registrar_evento(pasta, run_id, tipo, descricao, acao="", impacto="", quando=None):
    """Acrescenta uma linha a <pasta>/event_log.csv (Procedimento, Seção 20); cria o cabeçalho na primeira vez."""
    arq = Path(pasta) / "event_log.csv"; novo = not arq.exists()
    arq.parent.mkdir(parents=True, exist_ok=True)
    with open(arq, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if novo:
            w.writerow(EVENT_COLS)
        w.writerow([iso_utc(quando or agora_utc()), run_id, tipo, descricao, acao, impacto])


def tempo_continuo(esp32_ms):
    """Base de tempo contínua [ms] a partir de esp32_ms: a cada reinicialização do ESP32 (queda de esp32_ms) soma-se
    o último valor antes do reinício mais um período. É a mesma regra usada pela ponte ao publicar no MQTT e pelo
    reprocessamento em lote (scripts/16_bench_analysis.py), o que permite comparar online e lote amostra a amostra."""
    out, off, ant = [], 0, None
    for ms in esp32_ms:
        ms = int(ms)
        if ant is not None and ms < ant:
            off += ant - ms + PERIODO_MS
        out.append(ms + off); ant = ms
    return out


def _f(x):
    """Número ou None. Campo corrompido na serial (ex.: bytes trocados num reinício do ESP32) vira None → a
    amostra sai como 'invalid' no bruto em vez de derrubar a ponte."""
    try:
        return float(x) if x not in ("", None) else None
    except ValueError:
        return None


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class Ponte:
    def __init__(self, a, escrever_serial, relogio=None):
        self.a = a; self.run = a.run; self.escrever = escrever_serial
        self.relogio = relogio or agora_utc                 # horário do host (Edge), em UTC
        self.c = MQTTClient(f"rdtcond-ponte-{a.dut}", a.host, a.port)
        self.c.on_message = self._cmd; self.c.subscribe(f"{a.mqtt_prefixo}/{a.dut}/comando", 1)
        try:
            self.c.connect()
        except ConnectionError as e:
            print(f"[ponte] AVISO: {e}; o CSV bruto continua sendo gravado")
        self.topic = f"{a.mqtt_prefixo}/{a.dut}/telemetria"
        self.dir = Path(a.dir); self.dir.mkdir(parents=True, exist_ok=True)
        self.buf = []; self.stage = ""; self.seq = 0; self.t_unix0 = 0; self.cab = []; self.fw = ""; self.hdr = {}
        self.fh = None; self.w = None; self.arq = None; self.amp = False; self.dia = 0; self.data_dia = None; self.data0 = None
        self.n = 0; self.n_invalid = 0; self.n_lacuna = 0; self.n_reinicio = 0; self.n_flag = 0
        self.seq_ant = None; self.ms_ant = None; self.nota = ""; self.lock = threading.Lock()
        self.colunas = None; self.falhas = set(); self.porta_reaberta = False
        self.arq_n = 0; self.arq_t0 = self.arq_t1 = ""; self.arquivos = []; self.inicio = None
        self.manifest = self.dir / f"{a.run}_run_manifest.json"
        self.off_ms = 0                                 # base de tempo contínua para o gêmeo (ver tempo_continuo)
        self.evento("PONTE_INICIO", f"ponte serial iniciada ({a.porta or a.entrada}); prefixo {a.prefixo_arquivo}, "
                    f"run{a.run_num:02d}, fase inicial {a.fase or '-'}", "", "nenhum")
        if a.run:
            self.escrever(f"RUN {a.run}\n")
        self.fase_cmd = a.fase                          # última fase pedida: reenviada se o ESP32 reiniciar (2026-11-12)
        if a.fase:
            self.escrever(f"STAGE {a.fase}\n")

    def evento(self, tipo, descricao, acao="", impacto="", quando=None):
        try:
            registrar_evento(self.dir, self.run, tipo, descricao, acao, impacto, quando or self.relogio())
        except OSError as e:                              # o diário nunca derruba a gravação do bruto
            print(f"[ponte] falha ao gravar event_log.csv: {e}")

    # ------------------------------------------------------------------ comandos do painel
    def _cmd(self, topic, payload):
        try:
            d = json.loads(payload)
        except Exception:
            return
        if d.get("cmd") == "etapa":
            v = str(d.get("valor"))
            if v in FASES:
                self.fase_cmd = v; self.escrever(f"STAGE {v}\n")
        elif d.get("cmd") == "nota":
            txt = str(d.get("valor", ""))[:200]
            with self.lock:
                self.nota = (self.nota + " | " if self.nota else "") + txt
            if not d.get("registrado"):                 # --evento já escreveu no diário; o painel não
                self.evento(str(d.get("tipo") or "NOTA_OPERADOR"), txt, str(d.get("acao", "")), str(d.get("impacto", "")))
        elif d.get("cmd") == "run":
            print("[ponte] comando de run ignorado durante a gravação; reinicie a ponte com --run")
        elif d.get("cmd") == "forno":                       # ESP32 do forno (firmware 1.6.0): só comandos conhecidos
            v = str(d.get("valor", "")).strip()[:140]
            if FORNO_CMD.fullmatch(v):
                self.escrever(f"FORNO {v}\n")
                self.evento("FORNO_COMANDO", f"comando ao ESP32 do forno: {v}", "painel", "nenhum")
            else:
                print(f"[ponte] comando de forno recusado: {v!r}")
        elif d.get("cmd") == "hantek":                      # fw 1.11.0: corte de energia do osciloscópio (relé GPIO16, contato NF)
            v = str(d.get("valor", "")).strip()[:12]
            if HANTEK_CMD.fullmatch(v):
                self.escrever(f"HANTEK {v}\n")
                self.evento("HANTEK_COMANDO", f"comando de energia do Hantek ao ESP32: {v}", str(d.get("usuario") or "painel"), "nenhum")
            else:
                print(f"[ponte] comando do Hantek recusado: {v!r}")

    # ------------------------------------------------------------------ arquivos diários
    def _nome(self) -> Path:
        return self.dir / f"{self.a.prefixo_arquivo}_{self.data0:%Y%m%d}_run{self.a.run_num:02d}_day{self.dia:02d}_raw.csv"

    @staticmethod
    def _data_local(agora: datetime):
        return agora.astimezone().date() if agora.tzinfo else agora.date()   # rotação à meia-noite local

    def _abrir(self, agora: datetime):
        if self.data0 is None:
            self.data0 = self._data_local(agora); self.inicio = agora
        self.dia += 1; self.data_dia = self._data_local(agora); self.arq = self._nome()
        if self.arq.exists():
            raise SystemExit(f"[ponte] {self.arq} já existe: os brutos nunca são sobrescritos")
        self.fh = open(self.arq, "w", newline="", encoding="utf-8")
        for l in self.cab:
            self.fh.write(l + "\n")
        self.fh.write(f"# ponte_serial: run_id={self.run}; dia={self.dia}; aberto_em={iso_utc(agora)}\n")
        self.amp = any("ina228_vl:1" in l for l in self.cab)
        self.w = csv.writer(self.fh); self.w.writerow(RAW_COLS + (["vl_mv"] if self.amp else []) + EXTRA_COLS)
        self.arq_n = 0; self.arq_t0 = self.arq_t1 = ""
        print(f"[ponte] gravando {self.arq}")
        self.evento("ARQUIVO_ABERTO", f"{self.arq.name} (dia {self.dia})", "", "nenhum", agora)
        self._manifesto()

    def _fechar_arquivo(self):
        if not self.fh:
            return
        self.fh.close(); self.fh = None
        h = sha256(self.arq); tam = self.arq.stat().st_size
        with open(self.arq, encoding="utf-8") as f:
            n_linhas = sum(1 for _ in f)
        bkp = ""
        if self.a.dir_backup:                           # Seção 19: segunda cópia, conferida pelo hash
            try:
                destino = Path(self.a.dir_backup); destino.mkdir(parents=True, exist_ok=True)
                c = destino / self.arq.name
                if not c.exists():
                    shutil.copy2(self.arq, c)
                bkp = str(c) if sha256(c) == h else "ERRO_HASH"
            except OSError as e:
                bkp = f"ERRO: {e}"
        reg = self.dir / "raw_files.csv"
        cols = ["arquivo", "run_id", "dia", "fechado_em", "size_bytes", "sha256", "n_linhas", "n_amostras",
                "host_time_inicio", "host_time_fim", "backup"]
        if reg.exists():                                # registro antigo (6 colunas): ganha as colunas novas, vazias
            with open(reg, newline="", encoding="utf-8") as f:
                ant = list(csv.DictReader(f))
            with open(reg, newline="", encoding="utf-8") as f:
                cab = next(csv.reader(f), [])
            if cab != cols:
                with open(reg, "w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(ant)
        else:
            with open(reg, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(cols)
        with open(reg, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([self.arq.name, self.run, self.dia, iso_utc(self.relogio()), tam, h, n_linhas,
                                    self.arq_n, self.arq_t0, self.arq_t1, bkp])
        self.arquivos.append({"arquivo": self.arq.name, "sha256": h, "size_bytes": tam, "n_linhas": n_linhas,
                              "n_amostras": self.arq_n, "host_time_inicio": self.arq_t0, "host_time_fim": self.arq_t1,
                              "backup": bkp or None})
        self.evento("ARQUIVO_FECHADO", f"{self.arq.name}: {self.arq_n} amostras, {tam} bytes, sha256 {h[:16]}…",
                    "backup conferido" if bkp and not bkp.startswith("ERRO") else "copiar para o 2º local (BAIXAR_BRUTOS.bat)",
                    "nenhum")
        self._manifesto()
        print(f"[ponte] fechado {self.arq.name} (hash registrado em raw_files.csv)")

    # ------------------------------------------------------------------ manifesto do run (Seção 27)
    def _cab(self, chave):
        return self.hdr.get(chave, "")

    def _manifesto(self):
        def kv(txt):
            out = {}
            for parte in txt.split(";"):
                if "=" in parte:
                    k, v = parte.split("=", 1); out[k.strip()] = v.strip()
            return out
        ina, sen = kv(self._cab("ina228")), self._cab("sensores")
        fw_hash = ""
        fw_dir = HERE.parent / "firmware" / "esp32_rdt_cond"
        if fw_dir.exists():                             # hash das fontes do firmware que estão no Edge
            hh = hashlib.sha256()
            for f in sorted(fw_dir.glob("*.[hi]*")):
                hh.update(f.name.encode()); hh.update(f.read_bytes())
            fw_hash = hh.hexdigest()
        bancada = {}
        try:
            import yaml
            bancada = (yaml.safe_load((HERE.parent / "config" / "bench_e09_e10.yaml").read_text(encoding="utf-8")) or {}).get("dut", {})
        except Exception:                                # noqa: BLE001 (manifesto nunca derruba a ponte)
            pass
        ant = {}
        if self.manifest.exists():
            try:
                ant = json.loads(self.manifest.read_text(encoding="utf-8"))
            except ValueError:
                ant = {}
        m = {
            "run_id": self.run, "data_inicio": iso_utc(self.inicio) if self.inicio else None,
            "data_fim": self.arquivos[-1]["host_time_fim"] if self.arquivos and not self.fh else None,
            "operador": self.a.operador, "firmware_version": self.fw or None,
            "firmware_build": kv(self._cab("fw")).get("build"), "firmware_hash": fw_hash or None,
            "DUT_id": self.a.dut, "INA228_1_id": "0x40 (Vin/Iin)", "INA228_2_id": "0x41 (Vout/Iout)",
            "INA228_3_id": "0x44 (<V_L>, configuração ampliada)" if self.amp else None,
            "shunt_1_ohm": ina.get("rshunt_in"), "shunt_2_ohm": ina.get("rshunt_out"),
            "shunt_medido_ohm": ant.get("shunt_medido_ohm", {"shunt_1": None, "shunt_2": None}),
            "INA228_config": self._cab("ina228"), "calibracao": self._cab("cal"),
            "MAX31856_config": "tipo K, contínuo, rejeição 60 Hz, detecção de termopar aberto; " + self._cab("diag"),
            "DS18B20_resolution": "12 bits, conversão a 1 Hz, último valor válido retido (tamb_age_ms)",
            "sensores_no_boot": sen, "config_sensores": self._cab("config_sensores"),
            "taxa_quadro_hz": 1000 / PERIODO_MS,
            "PWM_frequency_hz": bancada.get("fsw_hz"), "PWM_duty": bancada.get("duty"), "Vin_setpoint": bancada.get("vin_v"),
            "current_limit": bancada.get("limite_corrente_a"), "Rload_nominal": bancada.get("rload_ohm"),
            "Rload_measured": ant.get("Rload_measured"),
            "arquivo_raw": [x["arquivo"] for x in self.arquivos] + ([self.arq.name] if self.fh else []),
            "SHA256_raw": {x["arquivo"]: x["sha256"] for x in self.arquivos},
            "arquivos": self.arquivos,
            "fotografias": ant.get("fotografias", []),
            "contadores": {"amostras": self.n, "com_flag": self.n_flag, "lacunas_sample_seq": self.n_lacuna,
                           "reinicios_esp32": self.n_reinicio},
            "observacao": "campos null são preenchidos à mão (shunt medido, Rload medida, fotografias); a ponte preserva o que já estiver no arquivo",
        }
        try:
            self.manifest.write_text(json.dumps(m, indent=1, ensure_ascii=False), encoding="utf-8")
        except OSError as e:
            print(f"[ponte] falha ao gravar o manifesto: {e}")

    # ------------------------------------------------------------------ amostras
    def _flags(self, r: dict, novo_fw: bool) -> list[str]:
        f = []
        if r["tamb_c"] is None or (novo_fw and (r["tamb_age_ms"] is None or r["tamb_age_ms"] > TAMB_IDADE_MAX_MS)):
            f.append("STALE_TAMB")
        if r["tcase_c"] is None or (r.get("tc_fault") not in (None, "", "00")):
            f.append("TCASE_SENSOR_FAULT")
        if r["vin_v"] is None or r["iin_a"] is None:
            f.append("INA228_1_FAULT")
        if r["vout_v"] is None or r["iout_a"] is None:
            f.append("INA228_2_FAULT")
        if any(r[c] is not None and not (lo <= r[c] <= hi) for c, (lo, hi) in FAIXAS.items()):
            f.append("OUT_OF_RANGE")
        return f

    def _extras(self):
        """Colunas do doutorado: ambiente real (DHT11 fora do forno) e estado do forno; vazias se o #forno tem mais de 150 s."""
        f = getattr(self, "forno_ult", None)
        if not f or time.monotonic() - getattr(self, "t_forno_ult", 0) > 150:
            return [""] * len(EXTRA_COLS)
        v = lambda x: "" if x is None else x  # noqa: E731
        return [v(f.get("tdht_c")), v(f.get("ur_pct")), v(f.get("sp_c")), v(f.get("rele")), v(f.get("vent"))]

    def _forno(self, l: str):
        """'#forno=TAG;estado=...;perfil=20:2016,...' (firmware 1.5/1.6) -> rdtcond/<DUT>/forno (retido) e diário."""
        partes = l[len("#forno="):].split(";")
        d = {"tag": partes[0]}
        for kv in partes[1:]:
            if "=" in kv:
                k, v = kv.split("=", 1); d[k] = v
        def n(x, cast=float):
            try:
                return cast(x) if x not in ("", None) else None
            except ValueError:
                return None
        perfil = []
        for it in (d.get("perfil") or "").split(","):
            if ":" in it:
                sp, mn = it.split(":", 1); lo = per = None
                if "~" in mn:
                    mn, cic = mn.split("~", 1); lo, _, per = cic.partition("@")
                perfil.append({"sp": n(sp), "min": n(mn, int), "lo": n(lo), "per": n(per, int)})
        cfg = {}                                            # fw 1.10.0: "nome:valor,nome:valor" -> {nome: valor}
        for it in (d.get("cfg") or "").split(","):
            if ":" in it:
                k, v = it.split(":", 1); x = n(v)
                if x is not None and re.fullmatch(r"[a-z_]{3,24}", k): cfg[k] = x
        out = {"v": 1, "dut": self.a.dut, "t_unix": self.relogio().timestamp(), "tag": d["tag"], "estado": d.get("estado"),
               "patamar": n(d.get("patamar"), int), "sp_c": n(d.get("sp_c")), "tamb_c": n(d.get("tamb_c")),
               "rele": n(d.get("rele"), int), "restante_min": n(d.get("restante_min"), int),
               "decorrido_min": n(d.get("decorrido_min"), int), "total_min": n(d.get("total_min"), int),
               "falha": d.get("falha"), "vent": n(d.get("vent"), int), "tdht_c": n(d.get("tdht_c")), "ur_pct": n(d.get("ur_pct")), "perfil": perfil, "cfg": cfg, "meia": n(d.get("meia"), int), "hant": n(d.get("hant"), int), "res": n(d.get("res"), int), "esp32_ms": n(d.get("esp32_ms"), int)}
        self.forno_ult = out; self.t_forno_ult = time.monotonic()
        self.c.publish(f"{self.a.mqtt_prefixo}/{self.a.dut}/forno", json.dumps(out, separators=(",", ":")), qos=1, retain=True)
        if d["tag"] not in FORNO_SEM_EVENTO:
            self.evento("FORNO", f"{d['tag']}: estado {d.get('estado')}, patamar {d.get('patamar')}, SP {d.get('sp_c') or '-'} °C, "
                        f"T {d.get('tamb_c') or '-'} °C, falha {d.get('falha')}", "", "nenhum")

    def linha(self, l: str, agora: datetime | None = None):
        l = l.strip()
        if not l:
            return
        if l.startswith("#forno="):
            try:
                self._forno(l)
            except Exception as e:                           # nunca derruba a gravação do bruto
                print(f"[ponte] linha #forno ignorada ({e})")
        if l.startswith("#"):
            if "=" in l:
                k, v = l[1:].split("=", 1); self.hdr[k] = v
            if l.startswith("#fw="):
                self.fw = l[4:].split(";")[0]
            if l.startswith("#colunas="):
                self.colunas = l[len("#colunas="):].split(",")
            if l.startswith("#etapa=") and self.fh is not None:
                self.evento("MUDANCA_FASE", f"fase {l[7:].split(';')[0]}", "", "nenhum (rótulo da coluna phase)")
            if self.fh is None:
                self.cab.append(l)
            else:
                self.fh.write(l + "\n")
            return
        if not l.startswith("D,"):
            return
        p = l.split(",")
        if len(p) < 11:
            return
        nomes = self.colunas if self.colunas and len(self.colunas) == len(p) else (COL_14 if len(p) == 15 else COL_13)
        d = dict(zip(nomes, p))
        novo_fw = "esp32_ms" in d
        try:
            seq, t_ms = int(d["seq"]), int(d.get("esp32_ms", d.get("t_ms")))
        except (ValueError, TypeError):                 # linha corrompida: fica registrada como comentário no bruto
            if self.fh is not None:
                self.fh.write("# linha_corrompida: " + l.replace("\n", " ")[:200] + "\n")
            return
        stage = d["stage"]
        agora = agora or self.relogio()
        if self.fh is None:
            self._abrir(agora)
        elif self._data_local(agora) != self.data_dia:  # rotação à meia-noite local; sample_seq não recomeça
            self._fechar_arquivo(); self._abrir(agora)
        r = {c: _f(d.get(c)) for c in ("vin_v", "iin_a", "vout_v", "iout_a", "tamb_c", "tcase_c", "tcase_diode_c", "vl_mv",
                                       "tamb_age_ms", "tcase_age_ms")}
        r["tc_fault"] = d.get("tc_fault")
        flags = self._flags(r, novo_fw)
        with self.lock:
            nota, self.nota = self.nota, ""
        if self.ms_ant is not None and t_ms < self.ms_ant:
            self.n_reinicio += 1; flags.append("ESP32_RESET"); self.off_ms += self.ms_ant - t_ms + PERIODO_MS
            nota = (nota + " | " if nota else "") + "reinicio_esp32"
            self.evento("ESP32_RESET", f"esp32_ms caiu de {self.ms_ant} para {t_ms}; sample_seq recomeçou em {seq}",
                        "nenhuma (a ponte continua o mesmo arquivo)", "quadros do boot perdidos; base de tempo contínua preservada")
            # 2026-11-12 (R18): no boot o firmware volta à fase padrão; a ponte reenvia o run e a última fase pedida
            if self.a.run: self.escrever(f"RUN {self.a.run}\n")
            if self.fase_cmd:
                self.escrever(f"STAGE {self.fase_cmd}\n")
                self.evento("FASE", f"fase {self.fase_cmd} reenviada ao ESP32 depois do reinício", "STAGE", "quadros do boot com a fase padrão do firmware")
        elif self.seq_ant is not None and seq > self.seq_ant + 1:
            self.n_lacuna += 1; flags.append("SERIAL_GAP")
            self.evento("SERIAL_GAP", f"sample_seq saltou de {self.seq_ant} para {seq} ({seq - self.seq_ant - 1} quadros perdidos)",
                        "nenhuma", "quadros ausentes; nada interpolado")
        elif self.porta_reaberta:
            flags.append("SERIAL_GAP")
        self.porta_reaberta = False
        for f in ("STALE_TAMB", "TCASE_SENSOR_FAULT", "INA228_1_FAULT", "INA228_2_FAULT", "OUT_OF_RANGE"):
            if (f in flags) != (f in self.falhas):      # só as transições vão para o diário
                extra = f" (registrador do MAX31856 = {r['tc_fault']})" if f == "TCASE_SENSOR_FAULT" and r["tc_fault"] else ""
                self.evento(f, ("início" if f in flags else "fim") + f" da condição {f}{extra} em sample_seq {seq}",
                            "verificar o sensor" if f in flags else "", IMPACTO[f] if f in flags else "condição encerrada")
                (self.falhas.add if f in flags else self.falhas.discard)(f)
        flag = ";".join(flags) if flags else "OK"
        if flags:
            self.n_flag += 1
        if any(x in flags for x in ("INA228_1_FAULT", "INA228_2_FAULT", "TCASE_SENSOR_FAULT", "OUT_OF_RANGE")) or r["tamb_c"] is None:
            self.n_invalid += 1
        self.seq_ant, self.ms_ant = seq, t_ms
        self.n += 1; self.arq_n += 1
        t_iso = iso_utc(agora)
        if not self.arq_t0:
            self.arq_t0 = t_iso
        self.arq_t1 = t_iso
        idade = lambda x: "" if x is None else int(x)  # noqa: E731
        self.w.writerow([t_iso, t_ms, seq, self.run, stage]
                        + ["" if r[c] is None else r[c] for c in ("vin_v", "iin_a", "vout_v", "iout_a", "tcase_c", "tamb_c")]
                        + [idade(r["tamb_age_ms"]), flag, nota, idade(r["tcase_age_ms"])]
                        + (["" if r["vl_mv"] is None else r["vl_mv"]] if self.amp else [])
                        + self._extras())
        if self.n % 50 == 0:
            self.fh.flush()
        if self.n % 3000 == 0:                          # a cada 5 min o manifesto mostra os contadores atualizados
            self._manifesto()
        if stage != self.stage and self.buf:
            self.flush()
        self.stage = stage
        if not self.buf:
            self.t_unix0 = agora.timestamp() * 1000
        v = [r[c] for c in ("vin_v", "iin_a", "vout_v", "iout_a", "tamb_c", "tcase_c", "tcase_diode_c", "vl_mv")]
        self.buf.append([t_ms + self.off_ms] + (v if v[7] is not None else v[:7]))   # tempo contínuo; o bruto guarda esp32_ms
        if len(self.buf) >= self.a.lote:
            self.flush()

    def flush(self):
        if not self.buf:
            return
        self.seq += 1
        msg = {"v": 1, "dut": self.a.dut, "run": self.run, "fw": self.fw, "seq": self.seq, "stage": self.stage,
               "t_unix_ms": int(self.t_unix0), "a": self.buf}
        self.c.publish(self.topic, json.dumps(msg, separators=(",", ":")), qos=1); self.buf = []

    def fechar(self):
        self.flush(); self._fechar_arquivo()
        resumo = (f"{self.n} amostras em {self.dia} arquivo(s); {self.n_flag} com quality_flag != OK, "
                  f"{self.n_lacuna} lacunas de sample_seq, {self.n_reinicio} reinicializações do ESP32")
        print(f"[ponte] {resumo}")
        self.evento("PONTE_FIM", resumo, "desligamento da ponte", "fim da gravação deste run")
        self._manifesto()
        self.c.disconnect()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Ponte serial → MQTT do RDT-Cond (Roteiro E09/E10 rev4)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--porta"); g.add_argument("--entrada")
    g.add_argument("--evento", metavar="TIPO", help="só registra um evento do operador em event_log.csv (Seção 20) e sai")
    ap.add_argument("--descricao", default=""); ap.add_argument("--acao", default=""); ap.add_argument("--impacto", default="")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--run", required=True, help="run_id (E09_BASELINE_R01, E10_LONG_R01, ...)")
    ap.add_argument("--prefixo-arquivo", choices=["E09CONT", "E09DEGR", "E10LONG", "M300CONT", "D01EST"])
    ap.add_argument("--run-num", type=int, default=1, help="número do run no nome do arquivo (run01, run02, ...)")
    ap.add_argument("--fase", choices=FASES, help="fase inicial enviada ao ESP32")
    ap.add_argument("--dir", default="data/experimental/raw")
    ap.add_argument("--t0-iso", help="só com --entrada: horário do host da primeira amostra")
    ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--port", type=int, default=1883)
    ap.add_argument("--mqtt-prefixo", default="rdtcond"); ap.add_argument("--dut", default="DUT01")
    ap.add_argument("--lote", type=int, default=10)
    ap.add_argument("--operador", default=getpass.getuser(), help="operador registrado no run_manifest.json")
    ap.add_argument("--dir-backup", help="segunda cópia de cada arquivo diário fechado, conferida pelo SHA-256 (Seção 19)")
    a = ap.parse_args(argv)
    if a.evento:                                        # evento do operador: diário + (se a ponte estiver rodando) coluna note
        registrar_evento(a.dir, a.run, a.evento, a.descricao, a.acao, a.impacto)
        try:
            c = MQTTClient(f"rdtcond-evento-{a.dut}", a.host, a.port); c.connect()
            c.publish(f"{a.mqtt_prefixo}/{a.dut}/comando", json.dumps({"cmd": "nota", "valor": f"{a.evento}: {a.descricao}",
                                                                        "registrado": True}), qos=1)
            c.disconnect()
        except Exception:                               # noqa: BLE001 (sem broker: o diário já tem o evento)
            pass
        print(f"evento {a.evento} registrado em {Path(a.dir) / 'event_log.csv'}")
        return
    if not a.prefixo_arquivo:
        ap.error("--prefixo-arquivo é obrigatório para gravar")
    if a.porta:
        import serial  # pyserial
        sp = serial.Serial(a.porta, a.baud, timeout=1)
        lock = threading.Lock()
        def escrever(s):
            with lock:
                try:
                    sp.write(s.encode())
                except Exception as e:                        # noqa: BLE001 (porta caindo: o laço principal reabre)
                    print(f"[ponte] falha ao escrever na porta: {e}", flush=True)
        p = Ponte(a, escrever)
        print(f"[ponte] {a.porta} → {a.host}:{a.port} | brutos em {a.dir}  (Ctrl+C encerra)")
        try:
            while True:
                try:
                    b = sp.readline()
                except (serial.SerialException, OSError) as e:  # USB caiu ou foi renumerada: reabre sem perder o run
                    print(f"[ponte] {datetime.now().isoformat(timespec='seconds')} porta perdida ({e}); reabrindo…", flush=True)
                    p.evento("SERIAL_GAP", f"porta serial perdida ({e})", "reabertura automática", "quadros ausentes até a reabertura")
                    try: sp.close()
                    except Exception: pass                    # noqa: E701,BLE001
                    while True:
                        time.sleep(2)
                        try:
                            sp = serial.Serial(a.porta, a.baud, timeout=1); break
                        except (serial.SerialException, OSError):
                            continue
                    print(f"[ponte] {datetime.now().isoformat(timespec='seconds')} porta reaberta; o mesmo arquivo bruto continua (lacuna visível nos tempos)", flush=True)
                    p.porta_reaberta = True; p.evento("SERIAL_GAP", "porta serial reaberta; o mesmo arquivo continua", "", "lacuna marcada com SERIAL_GAP")
                    continue
                if b:
                    p.linha(b.decode("utf-8", "replace"))
        except KeyboardInterrupt:
            pass
        p.fechar()
    else:
        t0 = datetime.fromisoformat(a.t0_iso) if a.t0_iso else datetime.now(timezone.utc)
        base = {"ms0": None, "off": 0}
        def relogio_replay(t_ms):            # tempo do host reconstruído (reinícios do ESP32 continuam o relógio)
            if base["ms0"] is None:
                base["ms0"] = t_ms
            if t_ms < base.get("ultimo", t_ms):
                base["off"] += base["ultimo"] - t_ms + 100
            base["ultimo"] = t_ms
            return t0 + timedelta(milliseconds=t_ms - base["ms0"] + base["off"])
        p = Ponte(a, lambda s: None, relogio=lambda: t0 + timedelta(milliseconds=base.get("ultimo", 0) - (base["ms0"] or 0) + base["off"]))
        with open(a.entrada, encoding="utf-8") as fh:
            for l in fh:
                if l.startswith("D,"):
                    try:
                        agora = relogio_replay(int(l.split(",")[2]))
                    except ValueError:
                        continue
                    p.linha(l, agora)
                else:
                    p.linha(l)
        p.fechar()


if __name__ == "__main__":
    main()

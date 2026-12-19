#!/usr/bin/env python3
"""Serviço de borda da bancada RDT-Cond (Raspberry Pi 3 B+, hostname rdtcond-edge).

Junta, no próprio Edge e sem depender de nenhum PC, os instrumentos da bancada ao gêmeo digital:

  RD6018 (USB, Modbus RTU) ─┐
  Atorch DL24 (BLE)         ├─► edge_bancada.py ─► rdtcond/<DUT>/painel (1 Hz)      ─► Node-RED (dashboard)
  OWON B33+ (BLE)           │      ▲  │             rdtcond/<DUT>/osc/forma (≈0,1 Hz)    no mesmo Pi, aberto
  Tektronix (USBTMC)       ─┘      │  └─ intertravamento (local) + comandos validados    pela nuvem (túnel)
  gêmeo (servico_gemeo.py) ── rdtcond/<DUT>/gemeo ─┘

O que roda aqui (processamento na borda):
  * leitura dos instrumentos, com idade da última amostra e estado da ligação;
  * indicadores dos painéis 4 e 5 (indicadores_rdt.py) sobre o estado do gêmeo;
  * comparações instrumento de referência × sensores do Edge;
  * intertravamento local: limites de aborto do roteiro (config congelada) → desliga a saída da RD6018 e,
    depois de alguns segundos, a carga; fica travado até ser rearmado pelo operador;
  * gateway de comandos remotos (rdtcond/<DUT>/bancada/comando): só ações e faixas permitidas em
    config_gemeo.yaml → bancada.comandos_remotos; tudo registrado em CSV com o resultado.

O gêmeo continua sem atuar no conversor: o intertravamento age só sobre a fonte e a carga da bancada, por
limites de segurança (não por R_H), e é registrado como divergência em metadata/E09_E10_decisions.csv.

Uso (na raiz do pacote):
  python twin/edge_bancada.py                       # instrumentos reais conforme config_gemeo.yaml
  python twin/edge_bancada.py --emular todos        # sem hardware (teste do dashboard)
  python twin/edge_bancada.py --emular atorch,osc   # emula só alguns
Dependências no Pi: pyserial (RD6018), bleak (Atorch e OWON). O osciloscópio usa o driver usbtmc do kernel.
"""
from __future__ import annotations
import argparse, asyncio, csv, json, math, os, random, re, struct, sys, threading, time
from datetime import datetime
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import indicadores_rdt as ir                                  # noqa: E402
from mqtt_min import MQTTClient                               # noqa: E402
from programa_estresse import ProgramaEstresse                # noqa: E402  (ensaio acelerado: fonte + carga + forno)

ROOT = Path(__file__).resolve().parents[1]


def agora():
    return time.time()


def _f(v):
    try:
        v = float(v)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


# ============================================================================================ RD6018
class RD6018:
    """Riden RD6018 pela USB (CH340, Modbus RTU 115200 8N1, escravo 1). Mapa: Baldanos/rd6006 registers.md.
    RD6018: tensão e corrente ÷100 (RD6006 usa corrente ÷1000); potência de saída em 32 bits (regs 12–13)."""
    nome = "rd6018"

    def __init__(self, c):
        import serial                                         # pyserial
        self.c = c; self.falhas = 0; self.reaberturas = 0
        self.ser = serial.Serial(c.get("porta", "/dev/ttyUSB1"), int(c.get("baud", 115200)), timeout=0.5)
        self.end = int(c.get("endereco", 1)); self.lock = threading.Lock()
        self.vres, self.ares = 100.0, 100.0
        regs = self._ler(0, 4)
        self.modelo = regs[0] // 10
        if self.modelo not in (6012, 6018, 6024):
            self.ares = 1000.0

    @staticmethod
    def _crc(b: bytes) -> bytes:
        crc = 0xFFFF
        for x in b:
            crc ^= x
            for _ in range(8):
                crc = (crc >> 1) ^ 0xA001 if crc & 1 else crc >> 1
        return struct.pack("<H", crc)

    def _tx(self, pdu: bytes, n_resp: int) -> bytes:
        msg = bytes([self.end]) + pdu
        msg += self._crc(msg)
        with self.lock:
            for _ in range(3):
                self.ser.reset_input_buffer(); self.ser.write(msg)
                r = self.ser.read(n_resp)
                if len(r) == n_resp and self._crc(r[:-2]) == r[-2:] and r[1] == pdu[0]:
                    self.falhas = 0; return r
                time.sleep(0.05)
        self.falhas += 1
        if self.falhas >= 3:                                  # 2026-11-12: o CH340 reenumera no transitório de desligar a
            self._reabrir()                                   # saída e a porta antiga fica morta: fecha e reabre /dev/rd6018
        raise IOError("RD6018 sem resposta Modbus válida")

    def _reabrir(self):
        import serial
        with self.lock:
            try: self.ser.close()
            except Exception: pass                            # noqa: BLE001
            try:
                self.ser = serial.Serial(self.c.get("porta", "/dev/ttyUSB1"), int(self.c.get("baud", 115200)), timeout=0.5)
                self.reaberturas += 1; self.falhas = 0
            except Exception:                                 # noqa: BLE001  porta ainda ausente: tenta de novo na próxima falha
                pass

    def _ler(self, reg, n):
        r = self._tx(struct.pack(">BHH", 3, reg, n), 5 + 2 * n)
        return list(struct.unpack(f">{n}H", r[3:3 + 2 * n]))

    def _escrever(self, reg, val):
        self._tx(struct.pack(">BHH", 6, reg, int(val)), 8)

    def ler(self):
        r = self._ler(0, 20); p = self._ler(82, 2)
        prot = {0: "nenhuma", 1: "OVP", 2: "OCP"}.get(r[16], f"código {r[16]}")
        return {"modelo": f"RD{r[0] // 10}", "v_set": r[8] / self.vres, "i_set": r[9] / self.ares,
                "v_out": r[10] / self.vres, "i_out": r[11] / self.ares, "p_out": ((r[12] << 16) | r[13]) / 100.0,
                "v_in": r[14] / self.vres, "t_int_c": -r[5] if r[4] else r[5], "protecao": prot,
                "modo": "CC" if r[17] else "CV", "saida": bool(r[18]), "ovp_v": p[0] / self.vres, "ocp_a": p[1] / self.ares}

    def saida(self, on: bool):
        try:
            self._escrever(18, 1 if on else 0)
        except IOError:                                       # a resposta pode se perder no transitório: confere pela leitura
            for _ in range(4):
                time.sleep(1.0)
                try:
                    if bool(self._ler(18, 1)[0]) == bool(on):
                        return f"confirmado na releitura do registro 18 (resposta ao comando perdida; porta reaberta {self.reaberturas}×)"
                except IOError:
                    pass
            raise

    def v_set(self, v: float):
        self._escrever(8, round(v * self.vres))

    def i_set(self, i: float):
        self._escrever(9, round(i * self.ares))

    def ovp_set(self, v: float):                              # 2026-12-09 (D01): proteção de sobretensão (reg. 82, a mesma que ler() lê)
        self._escrever(82, round(v * self.vres))

    def ocp_set(self, i: float):                              # proteção de sobrecorrente (reg. 83)
        self._escrever(83, round(i * self.ares))


class EmuRD:
    nome = "rd6018"

    def __init__(self, c, ctx):
        self.ctx = ctx; self.vs, self.is_, self.on = 48.0, 0.50, True; self.ovp, self.ocp = 50.0, 0.55

    def ler(self):
        m = (self.ctx.gemeo or {}).get("med", {})
        i = _f(m.get("iin_a")) if self.on else 0.0
        i = 0.158 if (self.on and i is None) else i
        v = self.vs if self.on else 0.0
        return {"modelo": "RD6018 (emulado)", "v_set": self.vs, "i_set": self.is_, "v_out": v + random.gauss(0, 0.005),
                "i_out": i, "p_out": v * i, "v_in": 60.1, "t_int_c": 31, "protecao": "nenhuma",
                "modo": "CC" if i >= self.is_ else "CV", "saida": self.on, "ovp_v": self.ovp, "ocp_a": self.ocp}

    def saida(self, on): self.on = bool(on)
    def v_set(self, v): self.vs = float(v)
    def i_set(self, i): self.is_ = float(i)
    def ovp_set(self, v): self.ovp = float(v)
    def ocp_set(self, i): self.ocp = float(i)


# ============================================================================================ BLE (Atorch, OWON)
class BleBase:
    """Ligação BLE com reconexão, num laço asyncio próprio (bleak). Subclasses tratam as notificações."""
    svc_notify = None

    def __init__(self, c, laco):
        self.c, self.laco = c, laco
        self.cliente = None; self.conectado = False; self.dados = {}; self.t_ult = None; self.erros = 0
        asyncio.run_coroutine_threadsafe(self._executar(), laco)

    async def _executar(self):
        from bleak import BleakClient, BleakScanner
        nome, end = self.c.get("nome"), self.c.get("endereco")
        while True:
            try:
                dev = (await BleakScanner.find_device_by_address(end, timeout=15) if end else
                       await BleakScanner.find_device_by_filter(lambda d, a: bool(d.name) and nome.lower() in d.name.lower(),
                                                                timeout=15))
                if dev is None:
                    await asyncio.sleep(5); continue
                async with BleakClient(dev) as cli:
                    self.cliente = cli
                    await cli.start_notify(self.svc_notify, lambda _h, b: self._notificacao(bytes(b)))
                    self.conectado = True
                    await self._ao_conectar()
                    while cli.is_connected:
                        await asyncio.sleep(1)
            except Exception as e:                            # noqa: BLE001 (reconecta sempre)
                self.erros += 1; self.ultimo_erro = str(e)
            self.conectado = False; self.cliente = None
            await asyncio.sleep(5)

    async def _ao_conectar(self):
        pass

    def escrever(self, b: bytes, timeout=3.0):
        if not self.cliente:
            raise IOError(f"{self.nome}: BLE desconectado")
        fut = asyncio.run_coroutine_threadsafe(self.cliente.write_gatt_char(self.svc_notify, b, response=False), self.laco)
        fut.result(timeout)

    def ler(self):
        return dict(self.dados)


UUID_FFE1 = "0000ffe1-0000-1000-8000-00805f9b34fb"
UUID_FFF4 = "0000fff4-0000-1000-8000-00805f9b34fb"
UUID_FFF3 = "0000fff3-0000-1000-8000-00805f9b34fb"


def atorch_chk(corpo: bytes) -> int:
    """Checksum Atorch: (soma dos bytes do tipo de mensagem ao penúltimo) & 0xFF, XOR 0x44."""
    return (sum(corpo) & 0xFF) ^ 0x44


def atorch_frames(buf: bytearray):
    """Extrai relatórios de 36 bytes (FF 55 01 02 …) do fluxo BLE (notificações chegam fragmentadas)."""
    out = []
    while True:
        i = buf.find(b"\xff\x55")
        if i < 0:
            del buf[:max(0, len(buf) - 1)]; break
        del buf[:i]
        if len(buf) < 4:
            break
        if buf[2] != 0x01:                                    # resposta a comando: FF 55 02 01 xx 00 00 chk
            if len(buf) < 8:
                break
            out.append(("resposta", bytes(buf[:8]))); del buf[:8]; continue
        if len(buf) < 36:
            break
        out.append(("relatorio", bytes(buf[:36]))); del buf[:36]
    return out


def atorch_decodificar(f: bytes) -> dict:
    """Relatório DC (tipo 02): tensão 3 B ×0,1 V (offset 4), corrente 3 B ×0,001 A (7), temperatura 2 B °C (24),
    tempo h (26–27), min (28), s (29). Capacidade e energia do aparelho não são usadas (unidade não confirmada):
    a energia é integrada no Edge. A DL24 Wi-Fi (BW150_BLE) manda o último byte fixo (0x23), sem a soma de
    verificação das DL24 antigas: chk_ok fica False nela e o quadro é aceito (o bruto vai para ATORCH_RAW)."""
    g = lambda a, n: int.from_bytes(f[a:a + n], "big")
    return {"tipo": f[3], "v": g(4, 3) * 0.1, "i": g(7, 3) * 0.001, "t_c": g(24, 2),
            "tempo_s": g(26, 2) * 3600 + f[28] * 60 + f[29], "chk_ok": f[35] == atorch_chk(f[2:35])}


def atorch_gravar_bruto(t: float, fr: bytes):
    """Guarda cada relatório da Atorch em hex (ATORCH_RAW_AAAAMMDD.csv): se algum campo estiver decodificado
    errado, tudo pode ser recalculado depois, sem refazer o ensaio."""
    try:
        d = ROOT / "data" / "experimental" / "bancada"; d.mkdir(parents=True, exist_ok=True)
        f = d / f"ATORCH_RAW_{datetime.fromtimestamp(t):%Y%m%d}.csv"; novo = not f.exists()
        with open(f, "a", encoding="utf-8") as fh:
            if novo:
                fh.write("t_unix,raw_hex\n")
            fh.write(f"{t:.3f},{fr.hex()}\n")
    except OSError:
        pass


class AtorchBLE(BleBase):
    """Carga Atorch DL24 por BLE (serviço FFE0, característica FFE1 para notificação e escrita).
    Liga/desliga: o protocolo Atorch só tem 'alternar' (FF 55 11 02 32 …); o PX-100 (B1 B2 01 01/00 00 B6) tem
    comandos explícitos e consulta de estado (B1 B2 10 00 00 B6) e é tentado na conexão. CR não é legível."""
    nome = "atorch"; svc_notify = UUID_FFE1
    TOGGLE = bytes.fromhex("FF551102320000000001")

    def __init__(self, c, laco):
        self.buf = bytearray(); self.px100 = None; self.wh = 0.0; self.t_int = None
        super().__init__(c, laco)

    async def _ao_conectar(self):
        try:                                                  # consulta PX-100 do estado da carga
            await self.cliente.write_gatt_char(self.svc_notify, bytes.fromhex("B1B2100000B6"), response=False)
        except Exception:                                     # noqa: BLE001
            pass

    def _notificacao(self, b):
        if b[:2] == b"\xca\xcb" and len(b) >= 7:              # resposta PX-100 → o modo explícito funciona
            self.px100 = True; self.dados["carga_ligada"] = bool(b[4]); return
        self.buf += b
        for tipo, fr in atorch_frames(self.buf):
            if tipo != "relatorio" or fr[3] != 0x02:
                continue
            d = atorch_decodificar(fr); t = agora()
            if self.t_int is not None and 0 < t - self.t_int < 10:
                self.wh += d["v"] * d["i"] * (t - self.t_int) / 3600.0
            self.t_int = t
            d.update({"p": d["v"] * d["i"], "wh_edge": self.wh})
            if not self.px100:
                d["carga_ligada"] = d["i"] > 0.003 if d["v"] > 5 else None   # inferido; None = indeterminado
            else:
                d["carga_ligada"] = self.dados.get("carga_ligada")
            self.dados = d; self.t_ult = t
            atorch_gravar_bruto(t, fr)

    def carga(self, on: bool):
        if not self.c.get("comandos_ble", True):
            raise IOError("liga/desliga da Atorch pelo BLE ainda não validado (bancada.atorch.comandos_ble: false): use o botão da carga")
        if self.px100:
            self.escrever(bytes([0xB1, 0xB2, 0x01, 1 if on else 0, 0x00, 0xB6]))
            self.dados["carga_ligada"] = bool(on); return
        atual = self.dados.get("carga_ligada")
        if atual is None:
            raise IOError("estado da carga indeterminado (sem tensão na entrada da Atorch): comando recusado")
        if atual != bool(on):
            self.escrever(self.TOGGLE)


class AtorchUSB:
    """Carga Atorch DL24 pela porta USB de dados (conversor USB-serial, 9600 8N1): os mesmos relatórios de 36 bytes
    (FF 55 01 02 …) e os mesmos comandos do BLE. ATENÇÃO: se o GND dessa USB estiver ligado ao terminal A− da carga,
    o cabo cria um caminho de retorno paralelo ao R1/INA228 nº2 (corrente de saída medida a menos); use isolador USB
    ou confirme com o multímetro que USB-GND × A− está aberto (README §4.1)."""
    nome = "atorch"
    TOGGLE = AtorchBLE.TOGGLE

    def __init__(self, c, laco=None):
        import serial                                         # pyserial
        self.ser = serial.Serial(c.get("porta", "/dev/atorch"), int(c.get("baud", 9600)), timeout=0.5)
        self.buf = bytearray(); self.px100 = None; self.wh = 0.0; self.t_int = None
        self.dados = {}; self.t_ult = None; self.lock = threading.Lock()
        threading.Thread(target=self._ler_sempre, daemon=True, name="atorch-usb").start()
        try:
            self.escrever(bytes.fromhex("B1B2100000B6"))      # consulta PX-100 do estado da carga (se suportada)
        except Exception:                                     # noqa: BLE001
            pass

    def _ler_sempre(self):
        while True:
            try:
                b = self.ser.read(64)
                if b:
                    AtorchBLE._notificacao(self, b)           # mesmo tratamento de quadros do BLE
            except Exception:                                 # noqa: BLE001
                time.sleep(1)

    def escrever(self, b: bytes, timeout=3.0):
        with self.lock:
            self.ser.write(b); self.ser.flush()

    def ler(self):
        return dict(self.dados)

    carga = AtorchBLE.carga


class AtorchHID:
    """Carga Atorch DL24 versão Wi-Fi ("APP ATORCH BW150", USB-C "PC-USB / HID-Data", VID:PID 0483:5750): USB HID
    de 64 bytes sem report ID, só pergunta-resposta. Consultas de leitura 55 05 01 03 EE FF (ajustes, floats big-endian)
    e 55 05 01 05 EE FF (medidas, inteiros little-endian ÷1000); respostas AA 05 01 <sub> … EE FF. Offsets conferidos
    com a tela da carga em 2026-10-27 (energia, capacidade, temperaturas, Rs, corte, OPP, OTP; tensão/corrente a
    confirmar com a carga ligada). Liga/desliga (55 05 01 25 01/00) só com comandos_usb: true, depois de validado.
    ATENÇÃO: o GND desta USB é o A− da carga → na bancada, só com isolador USB (ADuM3160)."""
    nome = "atorch"
    MODOS = {0: "CC", 1: "CV", 2: "CR", 3: "CP"}

    def __init__(self, c, laco=None):
        import glob
        self.c = c; dev = c.get("porta_hid", "/dev/atorch_hid")
        if not os.path.exists(dev):                           # sem a regra udev: procura pelo VID:PID
            dev = next((("/dev/" + os.path.basename(h)) for h in sorted(glob.glob("/sys/class/hidraw/hidraw*"))
                        if "00000483:00005750" in open(h + "/device/uevent").read().upper()), None)
            if not dev:
                raise IOError("Atorch USB HID (0483:5750) não encontrada")
        self.fd = os.open(dev, os.O_RDWR | os.O_NONBLOCK); self.dev = dev
        self.lock = threading.Lock(); self.dados = {}; self.t_ult = None; self.ajustes = {}; self.q03_ant = None
        self.t0 = None; self.tempo = 0.0; self.t_ant = None; self.sem_resp = 0; self.reaberturas = 0
        threading.Thread(target=self._ler_sempre, daemon=True, name="atorch-hid").start()

    def _pedir(self, sub: int, args: bytes = b"", espera=0.5):
        import select
        q = (bytes([0x55, 0x05, 0x01, sub]) + args + b"\xee\xff").ljust(64, b"\0")
        with self.lock:
            while True:                                       # descarta respostas atrasadas
                try:
                    if not os.read(self.fd, 64): break
                except BlockingIOError:
                    break
            os.write(self.fd, b"\0" + q)
            t = agora()
            while agora() - t < espera:
                r, _, _ = select.select([self.fd], [], [], 0.1)
                if r:
                    b = os.read(self.fd, 64)
                    if b[:4] == bytes([0xAA, 0x05, 0x01, sub]) and b[-2:] == b"\xee\xff":
                        return b
        return None

    def _enviar(self, sub: int, dados: bytes = b"\0\0\0\0"):
        """Comando de ajuste (2026-11-12, protocolo de sophusand/atorch-dl24p-python, PROTOCOL.md): 55 05 01 <cmd>
        d0 d1 d2 d3 EE FF, SEMPRE com 4 bytes de dados e SEM resposta; a confirmação é a releitura (03 ou 05)."""
        q = (bytes([0x55, 0x05, 0x01, sub]) + dados.ljust(4, b"\0")[:4] + b"\xee\xff").ljust(64, b"\0")
        with self.lock:
            os.write(self.fd, b"\0" + q)
        atorch_gravar_bruto(agora(), q[:10])

    @staticmethod
    def decodificar_medidas(b: bytes) -> dict:
        u = lambda o: struct.unpack_from("<I", b, o)[0]
        r = u(20)
        return {"ligada_flag": u(52) if u(52) in (0, 1) else None,
                "v": u(8) / 1000, "i": u(12) / 1000, "p": u(16) / 1000, "r_ohm": None if r >= 9999990 else r / 1000,
                "wh": u(24) / 1000, "mah": u(28) / 1000, "t_cpu_c": u(32) / 1000, "t_c": u(40) / 1000,
                "ventoinha": u(44), "sonda_ext": b[60] != 0x20, "t_ext_c": u(36) / 1000 if b[60] != 0x20 else None}

    @classmethod
    def decodificar_ajustes(cls, b: bytes) -> dict:
        f = lambda o: round(struct.unpack_from(">f", b, o)[0], 4)
        return {"setpoint": f(4), "v_corte_v": f(20), "p_max_w": f(36), "t_max_c": f(44), "modo": cls.MODOS.get(b[48])}

    def _ler_sempre(self):
        while True:
            try:
                b3 = self._pedir(0x03)
                if b3:
                    self.ajustes = self.decodificar_ajustes(b3)
                    if b3 != self.q03_ant: atorch_gravar_bruto(agora(), b3); self.q03_ant = b3
                b5 = self._pedir(0x05)
                self.sem_resp = 0 if (b3 or b5) else self.sem_resp + 1
                if self.sem_resp >= 6:                        # 2026-11-12: travou sem exceção (só deixou de responder): reabre
                    self.sem_resp = 0; self._reabrir(); time.sleep(1.0); continue
                if b5:
                    t = agora(); d = self.decodificar_medidas(b5); d.update(self.ajustes)
                    if self.t_ant and d["i"] > 0.003 and 0 < t - self.t_ant < 10: self.tempo += t - self.t_ant
                    self.t_ant = t
                    d.update({"wh_edge": d["wh"], "tempo_s": int(self.tempo), "chk_ok": True, "transporte": "hid",
                              "isolado_usb": bool(self.c.get("isolado_usb", False)),
                              "carga_ligada": bool(d["ligada_flag"]) if d.get("ligada_flag") is not None
                                              else ((d["i"] > 0.003) if d["v"] > 1 else None)})   # w12 = carga ligada (0/1)
                    self.dados = d; self.t_ult = t
                    atorch_gravar_bruto(t, b5)
            except Exception:                                 # noqa: BLE001  USB caiu (reset/reenumeração): reabre o hidraw
                time.sleep(2); self._reabrir()
            time.sleep(float(self.c.get("periodo_s", 0.5)))

    def _reabrir(self):
        import glob
        with self.lock:
            try: os.close(self.fd)
            except OSError: pass
            dev = self.c.get("porta_hid", "/dev/atorch_hid")
            if not os.path.exists(dev):
                dev = next((("/dev/" + os.path.basename(h)) for h in sorted(glob.glob("/sys/class/hidraw/hidraw*"))
                            if "00000483:00005750" in open(h + "/device/uevent").read().upper()), None)
            try:
                if dev: self.fd = os.open(dev, os.O_RDWR | os.O_NONBLOCK); self.dev = dev; self.reaberturas += 1
            except OSError:
                pass

    def ler(self):
        return dict(self.dados)

    def carga(self, on: bool):
        """Liga/desliga pela USB (55 05 01 25 01/00) e CONFIRMA: com tensão na entrada, espera a corrente subir
        (> 3 mA) ou cair (< 3 mA) em até 4 s; sem tensão, vale a resposta do aparelho ao comando. O quadro de
        resposta é gravado em ATORCH_RAW para auditoria. Devolve o texto da confirmação."""
        if not self.c.get("comandos_usb", False):
            raise IOError("liga/desliga da Atorch pela USB desabilitado (bancada.atorch.comandos_usb: false): use o botão da carga")
        # 2026-11-12: o 25 vai com 4 bytes de dados (antes ia com 1 e a carga ignorava) e não tem resposta;
        # confirma pelo estado explícito (w12 do relatório 05) e, com tensão, pela corrente
        r = None
        for tent in range(3):
            self._enviar(0x25, bytes([1 if on else 0, 0, 0, 0]))
            t1 = agora()
            while agora() - t1 < 2.0:
                time.sleep(0.25)
                if (self.dados or {}).get("ligada_flag") == (1 if on else 0) and (self.t_ult or 0) > t1:
                    r = True; break
            if r: break
            if tent < 2: self._reabrir(); time.sleep(0.5)
        t = agora()
        while agora() - t < 4.0:
            time.sleep(0.5); d = self.dados or {}
            v, i = d.get("v") or 0.0, d.get("i") or 0.0
            if v > 1.0 and ((i > 0.003) == bool(on)):
                return f"confirmado pela corrente ({i * 1000:.1f} mA com {v:.2f} V)"
        if (self.dados or {}).get("v", 0) > 1.0:
            raise IOError(f"a Atorch não confirmou: corrente não {'subiu' if on else 'caiu'} em 4 s "
                          f"(resposta {'recebida' if r else 'ausente'}); use o botão da carga")
        if r:
            return f"confirmado pelo estado da carga ({'ON' if on else 'OFF'}; sem tensão na entrada)"
        return "enviado 3× sem confirmação do estado (sem tensão na entrada): confirmação pela corrente quando a fonte ligar"


    MODO_CMD = {"CC": 0x47, "CV": 0x48, "CR": 0x49, "CP": 0x4A}

    def ajustar(self, campo: str, valor):
        """Ajustes pela USB (2026-11-12), conferidos na releitura 03: modo (47–4A, desliga a carga), setpoint do modo
        atual (21, float BE) e tensão de corte (29, float BE). Devolve o valor lido de volta."""
        if not self.c.get("comandos_usb", False):
            raise IOError("ajustes da Atorch pela USB desabilitados (bancada.atorch.comandos_usb: false)")
        if campo == "modo":
            m = str(valor).upper()
            if m not in self.MODO_CMD: raise ValueError(f"modo {valor} inválido")
            self._enviar(self.MODO_CMD[m]); chave, alvo = "modo", m
        elif campo in ("setpoint", "v_corte"):
            v = float(valor); self._enviar(0x21 if campo == "setpoint" else 0x29, struct.pack(">f", v))
            chave, alvo = ("setpoint" if campo == "setpoint" else "v_corte_v"), v
        else:
            raise ValueError(f"ajuste {campo} desconhecido")
        t = agora()
        while agora() - t < 3.0:
            time.sleep(0.3); lido = (self.ajustes or {}).get(chave)
            if lido is not None and (lido == alvo if campo == "modo" else abs(lido - alvo) <= max(0.01, 1e-3 * abs(alvo))):
                return f"{campo} = {lido} (lido de volta na Atorch)"
        raise IOError(f"a Atorch não confirmou {campo} = {valor} na releitura (lido: {(self.ajustes or {}).get(chave)})")


class EmuAtorch:
    nome = "atorch"

    def __init__(self, c, ctx):
        self.ctx, self.on, self.wh, self.t0, self.t_ult = ctx, True, 0.0, agora(), None; self.r = float(c.get("r_cr_ohm", 228.0))

    def ler(self):
        m = (self.ctx.gemeo or {}).get("med", {})
        v = _f(m.get("vout_v")) or 41.0
        i = v / self.r if self.on else 0.0
        self.wh += v * i / 3600.0; self.t_ult = agora()
        return {"tipo": 2, "v": round(v + random.gauss(0, 0.03), 1), "i": round(i, 3), "p": v * i, "t_c": 34,
                "tempo_s": int(agora() - self.t0), "chk_ok": True, "wh_edge": self.wh, "carga_ligada": self.on}

    def carga(self, on): self.on = bool(on)


OWON_FUNC = {0: ("V DC", "V"), 1: ("V AC", "V"), 2: ("A DC", "A"), 3: ("A AC", "A"), 4: ("Resistência", "Ω"),
             5: ("Capacitância", "F"), 6: ("Frequência", "Hz"), 7: ("Ciclo de trabalho", "%"), 8: ("Temperatura", "°C"),
             9: ("Temperatura", "°F"), 10: ("Diodo", "V"), 11: ("Continuidade", "Ω"), 12: ("hFE", ""), 13: ("NCV", "")}
OWON_PREF = {0: 1e-12, 1: 1e-9, 2: 1e-6, 3: 1e-3, 4: 1.0, 5: 1e3, 6: 1e6, 7: 1e9}


def owon_decodificar(b: bytes) -> dict | None:
    """Quadro de 6 bytes (B33+/B35T+/B41T+): três uint16 little-endian. w0: bits 0–2 casas decimais
    (7 = OL), 3–5 prefixo SI (4 = ×1), 6–9 função; w1: flags (0 HOLD, 1 REL, 2 AUTO, 3 bateria fraca, 4 MIN, 5 MAX);
    w2: módulo em 15 bits + sinal no bit 15."""
    if len(b) < 6:
        return None
    w0, w1, w2 = struct.unpack("<3H", b[:6])
    dec, pref, func = w0 & 7, (w0 >> 3) & 7, (w0 >> 6) & 0xF
    nome, unid = OWON_FUNC.get(func, (f"função {func}", ""))
    ol = dec == 7
    val = None if ol else (-1 if w2 & 0x8000 else 1) * (w2 & 0x7FFF) / 10 ** dec * OWON_PREF.get(pref, 1.0)
    return {"funcao": nome, "unidade": unid, "valor": val, "ol": ol, "hold": bool(w1 & 1), "rel": bool(w1 & 2),
            "auto": bool(w1 & 4), "bateria_fraca": bool(w1 & 8)}


class OwonBLE(BleBase):
    nome = "owon"; svc_notify = UUID_FFF4

    def _notificacao(self, b):
        d = owon_decodificar(b)
        if d:
            d["rotulo"] = self.c.get("rotulo", ""); self.dados = d; self.t_ult = agora()


class EmuOwon:
    nome = "owon"

    def __init__(self, c, ctx):
        self.c, self.ctx, self.t_ult = c, ctx, None

    def ler(self):
        m = (self.ctx.gemeo or {}).get("med", {})
        v = _f(m.get(self.c.get("canal_edge", "vout_v"))) or 41.0
        self.t_ult = agora()
        return {"funcao": "V DC", "unidade": "V", "valor": round(v * (1 + 0.002) + random.gauss(0, 0.002), 3), "ol": False,
                "hold": False, "rel": False, "auto": True, "bateria_fraca": False, "rotulo": self.c.get("rotulo", "")}


# ============================================================================================ Osciloscópio
class TekUSBTMC:
    """Tektronix por USBTMC (driver usbtmc do kernel, /dev/usbtmc0), SCPI cru. Ramo de medidas pelo *IDN?:
    TBS/TDS/MDO3xxx/DPO → MEASUrement:IMMed; séries 2/3/4/5/6 (MSO2x, MDO3x, MSO4x…) → MEASUrement:ADDMEAS."""
    nome = "osc"

    def __init__(self, c):
        self.c = c; self.fd = os.open(c.get("dispositivo", "/dev/usbtmc0"), os.O_RDWR); self.lock = threading.Lock()
        self.idn = self.q("*IDN?")
        mod = (self.idn.split(",") + ["", ""])[1].strip().upper()
        # séries novas (MSO22/24, MDO32/34, MSO44/46, MSO54…, LPD64) → ADDMEAS; modelos de 4 dígitos (TBS1052C,
        # TBS2104, MDO3024, MSO2024, DPO4034…) → IMMed
        self.familia = "addmeas" if re.match(r"^(MSO[2456]\d|MDO3\d|LPD6\d)[A-Z]?$", mod) else "imm"
        self.pre = "WFMPre" if mod.startswith(("TBS1", "TDS")) else "WFMOutpre"
        self.w("HEADer OFF"); self.meas_ids = {}

    def w(self, cmd: str):
        os.write(self.fd, (cmd + "\n").encode())

    def _ler(self) -> bytes:
        b = b""
        while not b.endswith(b"\n"):
            parte = os.read(self.fd, 65536)
            if not parte:
                break
            b += parte
        return b

    def q(self, cmd: str) -> str:
        with self.lock:
            self.w(cmd); return self._ler().decode(errors="replace").strip()

    def medidas(self):
        out = {}
        for m in lista_medidas(self.c):
            try:
                if self.familia == "imm":
                    with self.lock:
                        self.w(f"MEASUrement:IMMed:SOUrce1 {m['canal']}"); self.w(f"MEASUrement:IMMed:TYPe {m['tipo']}")
                    v = float(self.q("MEASUrement:IMMed:VALue?"))
                else:
                    if m["nome"] not in self.meas_ids:
                        self.w(f"MEASUrement:ADDMEAS {m['tipo']}")
                        n = len(self.meas_ids) + 1; self.meas_ids[m["nome"]] = n
                        self.w(f"MEASUrement:MEAS{n}:SOUrce1 {m['canal']}")
                    v = float(self.q(f"MEASUrement:MEAS{self.meas_ids[m['nome']]}:RESUlts:CURRentacq:MEAN?"))
                v = None if abs(v) > 9e36 else v * float(m.get("escala", 1.0))
            except Exception:                                 # noqa: BLE001
                v = None
            out[m["nome"]] = {"valor": v, "canal": m["canal"], "tipo": m["tipo"]}
        return out

    def forma(self, canal: str, pontos: int):
        with self.lock:
            for cmd in (f"DATa:SOUrce {canal}", "DATa:ENCdg RIBinary", "DATa:WIDth 1", "DATa:STARt 1", "DATa:STOP 1000000"):
                self.w(cmd)
            self.w("CURVe?"); raw = self._ler()
        g = lambda k: float(self.q(f"{self.pre}:{k}?"))
        xinc, xz, pt, ym, yo, yz = (g(k) for k in ("XINcr", "XZEro", "PT_Off", "YMUlt", "YOFf", "YZEro"))
        nd = int(raw[1:2]); n = int(raw[2:2 + nd]); dados = raw[2 + nd:2 + nd + n]
        y = [(v - yo) * ym + yz for v in struct.unpack(f">{n}b", dados)]
        t = [xz + (i - pt) * xinc for i in range(n)]
        return decimar(t, y, pontos)


class HantekUSB:
    """Osciloscópio Hantek DSO2000 (DSO2D15, USB 049f:505e) por USBTMC cru (pyusb/libusb): o driver usbtmc do
    kernel não recebe respostas deste aparelho (sonda de 2026-10-27). Cabeçalhos USBTMC montados aqui; depois de
    qualquer timeout faz abort/clear e descarta respostas atrasadas (o Hantek entrega a resposta velha na próxima
    leitura). Medidas: :MEASure:CHANnel<n>:ITEM? <item> (FREQuency, PDUTy, VPP, VMAX, VMIN…; ~1 s cada).
    Forma de onda: :WAVeform:DATA:ALL? em pacotes; o formato ainda é validado — os pacotes brutos vão para
    data/experimental/bancada/HANTEK_FORMA_<data>.bin e a forma só é publicada depois da validação."""
    nome = "osc"; familia = "hantek"

    def __init__(self, c):
        import usb.core, usb.util
        self.usb, self.uu, self.c = usb.core, usb.util, c; self.lock = threading.Lock(); self.tag = 0
        self._abrir(); self._limpar()
        try:
            self.idn = self.q("*IDN?")
        except Exception:                                     # noqa: BLE001
            # EPIPE (endpoint em STALL) na 1ª consulta: reset da USB do aparelho e nova abertura (2026-11-09)
            try: self.d.reset()
            except Exception: pass                            # noqa: E701,BLE001
            time.sleep(2.0); self._abrir(); self._limpar(); self.idn = self.q("*IDN?")
        if not self.idn or re.fullmatch(r"[-+0-9.eE]+", self.idn):
            self._limpar(); self.idn = self.q("*IDN?")
        # sem :MEASure:ENABle ON o Hantek devolve 0 em todas as medidas (sonda de 2026-11-10), mas a tabela de
        # medidas cobre a tela. Com osc.medidas_automaticas: false a tabela sai e as medidas vêm da forma de onda.
        with self.lock:
            self._w(":MEASure:ENABle " + ("ON" if self.c.get("medidas_automaticas", True) else "OFF"))

    def reset_usb(self):
        """Reset da USB do aparelho e nova abertura (2026-11-13): só a interface; ajustes e gerador ficam."""
        with self.lock:
            try: self.d.reset()
            except Exception: pass                            # noqa: E701,BLE001
            time.sleep(2.0); self._abrir(); self._limpar()

    def _abrir(self):
        d = self.usb.find(idVendor=0x049F, idProduct=0x505E)
        if d is None:
            raise IOError("Hantek (049f:505e) não encontrado na USB")
        for i in range(2):
            try:
                if d.is_kernel_driver_active(i): d.detach_kernel_driver(i)
            except Exception:                                 # noqa: BLE001
                pass
        try:
            d.set_configuration()
        except self.usb.USBError:
            pass
        itf = d.get_active_configuration()[(0, 0)]; uu = self.uu
        bulk = lambda direc: uu.find_descriptor(itf, custom_match=lambda e: uu.endpoint_direction(e.bEndpointAddress) == direc and (e.bmAttributes & 3) == 2)
        self.d, self.ep_o, self.ep_i = d, bulk(uu.ENDPOINT_OUT), bulk(uu.ENDPOINT_IN)

    def _limpar(self):
        d = self.d
        for req, ep in ((1, self.ep_o.bEndpointAddress), (3, self.ep_i.bEndpointAddress)):
            try: d.ctrl_transfer(0xA2, req, self.tag, ep, 2, 1000)
            except Exception: pass                            # noqa: E701,BLE001
        try:
            d.ctrl_transfer(0xA1, 5, 0, 0, 1, 1000)
            for _ in range(10):
                if bytes(d.ctrl_transfer(0xA1, 6, 0, 0, 2, 1000))[0] != 2: break
                time.sleep(0.1)
        except Exception:                                     # noqa: BLE001
            pass
        for ep in (self.ep_o, self.ep_i):                     # STALL também no OUT dá "[Errno 32] Pipe error"
            try: d.clear_halt(ep)
            except Exception: pass                            # noqa: E701,BLE001
        try:
            while True: self.ep_i.read(4096, 200)
        except Exception:                                     # noqa: BLE001
            pass

    def _ntag(self):
        self.tag = self.tag % 255 + 1; return self.tag

    def _escrever(self, txt: str):
        b = txt.encode(); t = self._ntag()
        h = struct.pack("<BBBBIBBBB", 1, t, (~t) & 0xFF, 0, len(b), 1, 0, 0, 0)
        self.ep_o.write(h + b + b"\0" * ((4 - len(b) % 4) % 4), 2000)

    def _ler(self, maximo=65536, to=4000):
        t = self._ntag()
        self.ep_o.write(struct.pack("<BBBBIBBBB", 2, t, (~t) & 0xFF, 0, maximo, 0, 0, 0, 0), 2000)
        r = bytes(self.ep_i.read(maximo + 12, to)); n = struct.unpack_from("<I", r, 4)[0]
        return r[12:12 + n]

    def _q(self, cmd: str, espera=0.1, to=4000) -> str:          # sem o lock (quem chama já o tem)
        try:
            self._escrever(cmd); time.sleep(espera); return self._ler(to=to).decode(errors="replace").strip()
        except Exception:                                     # noqa: BLE001
            self._limpar(); raise

    def q(self, cmd: str, espera=0.1, to=4000) -> str:
        with self.lock:
            return self._q(cmd, espera, to)

    def _w(self, cmd: str, espera=0.15):                       # comando sem resposta (sem o lock)
        self._escrever(cmd); time.sleep(espera)

    # ---------------------------------------------------------------- configuração (leitura e comandos remotos)
    CONSULTAS = {"ch1_escala": ":CHANnel1:SCALe?", "ch2_escala": ":CHANnel2:SCALe?",
                 "ch1_offset": ":CHANnel1:OFFSet?", "ch2_offset": ":CHANnel2:OFFSet?",
                 "ch1_sonda": ":CHANnel1:PROBe?", "ch2_sonda": ":CHANnel2:PROBe?",
                 "ch1_acopl": ":CHANnel1:COUPling?", "ch2_acopl": ":CHANnel2:COUPling?",
                 "ch1_tela": ":CHANnel1:DISPlay?", "ch2_tela": ":CHANnel2:DISPlay?",
                 "base_tempo": ":TIMebase:SCALe?", "atraso": ":TIMebase:POSition?",
                 "trig_fonte": ":TRIGger:EDGE:SOURce?", "trig_nivel": ":TRIGger:EDGE:LEVel?",
                 "trig_varredura": ":TRIGger:SWEep?", "aquisicao": ":RUNning?", "taxa": ":ACQuire:SRATe?",
                 # gerador interno (DDS) que comanda o HIN: o ajuste lido do aparelho, mostrado AO LADO da medida
                 "gerador_freq": ":DDS:FREQuency?", "gerador_duty": ":DDS:DUTY?", "gerador": ":DDS:SWITch?",
                 "gerador_amp": ":DDS:AMP?", "gerador_offset": ":DDS:OFFSet?"}
    SEM_RESPOSTA = set()                                      # consultas que o firmware não responde: não repete

    def config(self) -> dict:
        out = {}
        with self.lock:
            for k, cmd in self.CONSULTAS.items():
                if k in self.SEM_RESPOSTA:
                    out[k] = None; continue
                try:
                    r = self._q(cmd, 0.1, 2000)
                    try: out[k] = float(r)
                    except ValueError: out[k] = r
                except Exception:                             # noqa: BLE001
                    out[k] = None
                    if k.startswith("gerador_"):
                        self.SEM_RESPOSTA.add(k); self._limpar()
        return out

    def configurar(self, acao: str, valor) -> str:
        """Comandos remotos já validados em faixa pelo Edge; devolve o valor lido de volta no aparelho."""
        n = acao[2] if acao[:2] == "ch" and acao[2] in "12" else None
        num = lambda: float(valor)
        cmd = {
            "escala": lambda: f":CHANnel{n}:SCALe {num():g}", "offset": lambda: f":CHANnel{n}:OFFSet {num():g}",
            "sonda": lambda: f":CHANnel{n}:PROBe {int(num())}", "acopl": lambda: f":CHANnel{n}:COUPling {valor}",
            "tela": lambda: f":CHANnel{n}:DISPlay {'ON' if valor else 'OFF'}",
        }.get(acao[4:]) if n else {
            "base_tempo": lambda: f":TIMebase:SCALe {num():g}", "atraso": lambda: f":TIMebase:POSition {num():g}",
            "trig_fonte": lambda: f":TRIGger:EDGE:SOURce CHANnel{str(valor)[-1]}",
            "trig_nivel": lambda: f":TRIGger:EDGE:LEVel {num():g}", "trig_varredura": lambda: f":TRIGger:SWEep {valor}",
            "aquisicao": lambda: ":RUN" if str(valor).upper() == "RUN" else ":STOP", "autoset": lambda: ":AUToset",
            # gerador interno (DDS) que comanda o HIN do driver: liga/desliga a saída e lê de volta (2026-11-11)
            "gerador": lambda: f":DDS:SWITch {'ON' if str(valor).upper() in ('ON', '1', 'TRUE') else 'OFF'}",
            # 2026-11-12: amplitude e offset do PWM no HIN (0–3,5 V deixava pouca margem sobre o limiar do IR2101)
            "gerador_amp": lambda: f":DDS:AMP {num():g}", "gerador_offset": lambda: f":DDS:OFFSet {num():g}",
        }.get(acao)
        if cmd is None:
            raise ValueError(f"ajuste do osciloscópio desconhecido: {acao}")
        with self.lock:
            self._w(cmd(), 0.4 if acao != "autoset" else 3.0)
            cons = self.CONSULTAS.get(acao)
            if not cons:
                return "enviado"
            try:
                return self._q(cons, 0.15, 2000)
            except Exception:                                 # noqa: BLE001
                self._limpar()                                # o Hantek entregaria a resposta atrasada na próxima leitura
                return "enviado; o aparelho não respondeu à leitura de volta (confira na tela)"

    # ---------------------------------------------------------------- formas de onda (formato decodificado em 2026-11-10)
    def _captura(self):
        """:WAVeform:DATA:ALL? repetido devolve em ciclo: cabeçalho (128 B: offsets, canais, taxa, trigger) e
        pacotes de 4000 amostras int8. Firmware 1.1.0: com CH1 e CH2 na tela os pacotes de dados trazem só o CH1;
        vale o 1º pacote de dados, que é sempre o do canal visível de menor número. Depois de mudar a tela o
        cabeçalho pode vir depois dos dados; por isso lê até ter os dois (no máximo 8 consultas)."""
        cab, dados = None, None
        for _ in range(8):
            self._escrever(":WAVeform:DATA:ALL?"); time.sleep(0.05); r = self._ler(maximo=65536, to=4000)
            if not r.startswith(b"#9") or len(r) < 29:
                continue
            L = int(r[2:11])
            if L == 128:
                h = r[29:].decode("latin1")
                try:
                    cab = {"offsets": [int(h[2 + 4 * k:6 + 4 * k]) for k in range(4)], "canais": h[50:54],
                           "taxa": float(h[54:63]), "t_trig": float(h[69:78])}
                except ValueError:
                    cab = None
            elif L > 29 and dados is None:
                dados = [b - 256 if b > 127 else b for b in r[29:L]]
            if cab and dados is not None:
                break
        if dados is None:
            raise IOError("forma de onda do Hantek sem pacote de dados")
        return cab, dados

    def forma(self, canal: str, pontos: int):
        """Gate (CH1) e SW (CH2) do MESMO quadro: STOP, lê o CH1, esconde o CH1 para ler o CH2, mostra de novo, RUN.
        Volts = (amostra − offset) / 25 × V/div (25 contagens por divisão)."""
        with self.lock:
            tela = {n: self._q(f":CHANnel{n}:DISPlay?", 0.1, 2000).strip() in ("1", "ON") for n in (1, 2)}
            vdiv = {n: float(self._q(f":CHANnel{n}:SCALe?", 0.1, 2000)) for n in (1, 2)}
            voff = {n: float(self._q(f":CHANnel{n}:OFFSet?", 0.1, 2000)) for n in (1, 2)}   # V; contagens = V/(V/div)·25
            try:
                taxa0 = float(self._q(":ACQuire:SRATe?", 0.1, 2000))
            except Exception:                                 # noqa: BLE001
                taxa0 = 1.25e8
            caps = {}
            try:
                self._w(":STOP", 0.3)
                if tela[1]:
                    caps[1] = self._captura()
                if tela[2]:
                    if tela[1]:
                        self._w(":CHANnel1:DISPlay OFF", 0.3)
                    try:
                        caps[2] = self._captura()
                        # 2026-12-12: às vezes o firmware ainda devolve o CH1 como se fosse o CH2 (pacote idêntico ao do CH1:
                        # gate e SW iguais e V_GS = 0 no painel). Repete a leitura do CH2, com mais espera, até vir diferente.
                        for _tent in range(3):
                            if not (tela[1] and 1 in caps and caps[2][1] == caps[1][1]):
                                break
                            self._w(":CHANnel1:DISPlay OFF", 0.6)
                            caps[2] = self._captura()
                    finally:
                        if tela[1]:
                            self._w(":CHANnel1:DISPlay ON", 0.2)
            finally:
                self._w(":RUN", 0.1)
        rot = self.c.get("rotulos", {}) or {}
        series, volts, meta = [], {}, {"vdiv": vdiv, "saturado": {}}
        for n, (cab, d) in caps.items():
            off = voff[n] / vdiv[n] * 25.0                     # = cabeçalho ("-078" para −15,6 V a 5 V/div)
            taxa = (cab or {}).get("taxa") or taxa0
            y = [(a - off) / 25.0 * vdiv[n] for a in d]
            t = [(i - len(d) / 2) / taxa for i in range(len(d))]
            volts[n] = (t, y)
            meta["taxa"] = taxa; meta["saturado"][f"CH{n}"] = round(sum(1 for a in d if a >= 127 or a <= -128) / len(d), 3)
            meta.setdefault("estat", {})[f"CH{n}"] = {"VMAX": max(y), "VMIN": min(y), "VPP": max(y) - min(y),
                                                      "VAVG": sum(y) / len(y)}
            tt, yy = decimar(t, y, pontos)
            series.append({"canal": f"CH{n}", "nome": rot.get(f"CH{n}", f"CH{n}"), "t": tt, "y": yy})
        if 1 in volts and 2 in volts and len(volts[1][1]) == len(volts[2][1]):
            t, y1 = volts[1]; y2 = volts[2][1]
            # o CH2 é lido depois de esconder o CH1 e pode vir deslocado no tempo (visto em 10/11/2026: V_GS com
            # degraus de −40 V). Alinha pelo atraso em que CH1 ≈ CH2 no tempo desligado (gate = SW com V_GS = 0).
            # 2026-11-11: alinhamento pelas bordas de descida (gate e SW caem juntos no desligamento) e CORTE da sobra
            # (antes a sobra era preenchida com um valor fixo, que virava um degrau falso no V_GS e dava 200 kHz/55 %).
            k, metodo = alinhar_bordas(y1, y2, meta.get("taxa", 1.25e8))
            meta["atraso_ch2_amostras"] = k; meta["alinhamento"] = metodo
            if k is None:                                 # sem bordas confiáveis: não mede (o custo dava 408 kHz em 11/11)
                meta["vgs"] = None
                return {"series": series, "meta": meta}
            if k:
                a, b = max(0, -k), len(y1) - max(0, k)        # trecho em que y1[i] e y2[i+k] existem
                t, y1, y2 = t[a:b], y1[a:b], y2[a + k:b + k]
                series = [dict(x, **dict(zip(("t", "y"), decimar(t, y2 if x["canal"] == "CH2" else y1, pontos))))
                          if x["canal"] in ("CH1", "CH2") else x for x in series]
            vgs = [a - b for a, b in zip(y1, y2)]
            tt, yy = decimar(t, vgs, pontos)
            series.append({"canal": "CH1−CH2", "nome": rot.get("VGS", "V_GS (CH1 − CH2)"), "t": tt, "y": yy})
            # f_sw e D só com o MOSFET de fato conduzindo: V_GS alto E SW alto. No intervalo do diodo (~1 µs) o SW cai a
            # −8 V nas pontas (indutância do terra) e o gate a +2 V, e a diferença imita um segundo pulso de ~9 V por
            # período (visto em 11/11: 229–325 kHz e duty 57–66 % com a forma correta na tela).
            s2 = sorted(y2); sw_meio = (s2[int(0.02 * len(s2))] + s2[int(0.98 * len(s2)) - 1]) / 2
            meta["vgs"] = pulso_medidas([v if s > sw_meio else 0.0 for v, s in zip(vgs, y2)], meta.get("taxa", 1.25e8))
        return {"series": series, "meta": meta}

    def medidas(self):
        out = {}
        for m in lista_medidas(self.c):
            ch = str(m["canal"]).upper().replace("CH", "")
            try:
                v = float(self.q(f":MEASure:CHANnel{ch}:ITEM? {m['tipo']}", espera=0.3, to=3000))
                v = None if abs(v) > 9e36 else v * float(m.get("escala", 1.0))
            except Exception:                                 # noqa: BLE001
                v = None
            out[m["nome"]] = {"valor": v, "canal": m["canal"], "tipo": m["tipo"]}
        return out


def bordas_descida(y, frac=0.25):
    """Índices em que y cai abaixo de lo + frac·(hi − lo) (lo, hi = percentis 2 e 98), com histerese de 10 %."""
    ys = sorted(y); lo, hi = ys[int(0.02 * len(ys))], ys[int(0.98 * len(ys)) - 1]; exc = hi - lo
    if exc < 5.0:
        return []
    lim, h = lo + frac * exc, 0.1 * exc
    out, alto = [], y[0] > lim
    for i, v in enumerate(y):
        if alto and v < lim - h:
            alto = False; out.append(i)
        elif not alto and v > lim + h:
            alto = True
    return out


def alinhar_bordas(y1, y2, taxa):
    """Atraso k (amostras) de y2 em relação a y1 pelas bordas de descida: no desligamento o driver leva o gate ao
    SW e os dois caem juntos para perto de 0 V (diodo em condução). Cada borda do gate é casada com a borda do SW
    mais próxima (menos de meio período); k = mediana das diferenças. None se não houver bordas confiáveis."""
    b1, b2 = bordas_descida(y1), bordas_descida(y2)
    if len(b1) < 2 or len(b2) < 2:
        return None, "sem_bordas"
    per = (b1[-1] - b1[0]) / (len(b1) - 1)
    difs = []
    for e in b1:
        j = min(b2, key=lambda f: abs(f - e))
        if abs(j - e) < 0.5 * per:
            difs.append(j - e)
    if len(difs) < 2:
        return None, "sem_pares"
    difs.sort(); k = difs[len(difs) // 2]
    if max(abs(d - k) for d in difs) > max(8, 0.05 * per):   # bordas não coerentes entre si: não confia
        return None, "bordas_incoerentes"
    return k, "bordas"


def alinhar_atraso(y1, y2, frac=0.25):
    """Atraso k (amostras) que leva y2[i+k] sobre y1[i]: minimiza o percentil 40 de |y1 − y2| (no tempo desligado,
    > 50 % do período, o gate segue o SW). Busca grossa a cada 4 amostras em ±frac·n e refino de ±4."""
    n = len(y1)
    if n < 100 or len(y2) != n:
        return 0
    def custo(k, passo):
        d = sorted(abs(y1[i] - y2[i + k]) for i in range(max(0, -k), min(n, n - k), passo))
        return d[int(0.4 * len(d))] if d else 9e9
    L = int(frac * n)
    k0 = min(range(-L, L + 1, 4), key=lambda k: custo(k, 4))
    k1 = min(range(k0 - 4, k0 + 5), key=lambda k: custo(k, 1))
    return k1 if custo(k1, 1) < 0.8 * custo(0, 1) else 0          # só desloca se melhorar de fato


def pulso_medidas(y, taxa):
    """f_sw e duty de um sinal de pulso (V_GS) pela forma de onda: limiar no meio, histerese de 10 % da excursão,
    só períodos completos. Usado quando a medida do osciloscópio falha (canal cortado na tela)."""
    if not y or taxa <= 0:
        return None
    w = max(5, len(y) // 200) | 1                         # mediana móvel: tira os picos curtos sem mover as bordas
    m = w // 2; jan = (sorted(y[max(0, i - m):i + m + 1]) for i in range(len(y))); y = [j[len(j) // 2] for j in jan]
    ys = sorted(y); lo, hi = ys[int(0.05 * len(ys))], ys[int(0.95 * len(ys)) - 1]; exc = hi - lo   # percentis: ignora os
    # picos de comutação do V_GS (CH1 − CH2 com defasagem entre pontas), que com mín/máx deslocavam o limiar (duty 91 %)
    if exc < 2.0:
        return None
    lim, h = lo + exc / 2, exc * 0.1
    est, sub = y[0] > lim, []
    for i, v in enumerate(y):
        if not est and v > lim + h:
            est = True; sub.append(i)
        elif est and v < lim - h:
            est = False
    if len(sub) < 2:
        return None
    per = (sub[-1] - sub[0]) / (len(sub) - 1)
    alto = sum(1 for v in y[sub[0]:sub[-1]] if v > lim) / (sub[-1] - sub[0])
    return {"fsw_hz": taxa / per, "duty": alto, "alto_v": sorted(y)[int(0.95 * len(y))], "periodos": len(sub) - 1}


def lista_medidas(c):
    """Medidas do osciloscópio: 'medidas' (referência) ou 'medidas_ampliada' quando osc.modo = ampliada
    (CH1 passa do HIN/SW para V_out em AC: ripple → ESR; o SW fica no outro canal, com VMIN → −V_F do diodo)."""
    return c.get("medidas_ampliada", []) if c.get("modo") == "ampliada" and c.get("medidas_ampliada") else c.get("medidas", [])


def decimar(t, y, pontos):
    """Min-máx por janela: preserva picos de comutação (overshoot, ringing) ao reduzir a forma de onda."""
    n = len(y)
    if n <= pontos:
        return t, y
    passo = n / (pontos / 2); tt, yy = [], []
    for k in range(int(pontos / 2)):
        a, b = int(k * passo), max(int((k + 1) * passo), int(k * passo) + 1)
        seg = y[a:b]; i_min = a + seg.index(min(seg)); i_max = a + seg.index(max(seg))
        for i in sorted((i_min, i_max)):
            tt.append(t[i]); yy.append(y[i])
    return tt, yy


class EmuOsc:
    nome = "osc"; idn = "TEKTRONIX,EMULADO,0,CF:91.1CT FV:0"; familia = "emulado"

    def __init__(self, c, ctx):
        self.c, self.ctx = c, ctx

    def medidas(self):
        base = {"fsw_hz": 100000 * (1 + random.gauss(0, 2e-4)), "duty": 0.45 + random.gauss(0, 1e-3),
                "sw_pk2pk_v": 52.0 + random.gauss(0, 0.3), "sw_max_v": 50.5 + random.gauss(0, 0.2),
                "ripple_vpp_v": 0.08 + random.gauss(0, 0.004)}
        base["sw_min_v"] = -0.55 + random.gauss(0, 0.02)
        return {m["nome"]: {"valor": base.get(m["nome"]), "canal": m["canal"], "tipo": m["tipo"]} for m in lista_medidas(self.c)}

    def forma(self, canal, pontos):
        """Nó SW em DCM: 48 V durante D·T, diodo (−0,5 V) por d2·T, depois oscilação L–Coss em torno de Vout."""
        m = (self.ctx.gemeo or {}).get("med", {})
        vin, vout = _f(m.get("vin_v")) or 48.0, _f(m.get("vout_v")) or 41.0
        T, D = 1e-5, 0.45; d2 = min(D * (vin - vout) / vout, 1 - D); n = 2000
        t = [i * 2 * T / n for i in range(n)]; y = []
        for ti in t:
            f = (ti % T) / T
            if f < D:
                v = vin + (2.5 * math.exp(-(f * T) / 6e-8) * math.sin(2 * math.pi * 8e6 * f * T))
            elif f < D + d2:
                v = -0.5
            else:
                tau = (f - D - d2) * T
                v = vout + (vout + 0.5) * math.exp(-tau / 1.2e-6) * -math.cos(2 * math.pi * 1.1e6 * tau)
            y.append(v + random.gauss(0, 0.15))
        return decimar(t, y, pontos)


# ============================================================================================ contexto / serviço
class Contexto:
    def __init__(self):
        self.gemeo = None; self.t_gemeo = None; self.lock = threading.Lock()
        self.forno = None; self.t_forno = None          # última mensagem rdtcond/<DUT>/forno (ESP32 1.7.0)


class Intertravamento:
    """Limites de aborto do roteiro E09/E10 (config congelada) + proteções dos instrumentos. Ao disparar:
    desliga a saída da RD6018, espera atraso_carga_s e desliga a carga; fica travado até 'rearmar'."""

    def __init__(self, c, al_gemeo, servico):
        self.c, self.al, self.sv = c, al_gemeo, servico
        self.atuar = bool(c.get("atuar", True)); self.estado = "armado" if self.atuar else "desativado"
        self.ultimo = None; self.ativos = []

    def avaliar(self, ctx, inst):
        a = []
        def add(cod, nivel, msg, desliga):
            a.append({"codigo": cod, "nivel": nivel, "msg": msg, "desliga": desliga})
        idade = agora() - ctx.t_gemeo if ctx.t_gemeo else None
        rd = inst.get("rd6018") or {}
        fresco = idade is not None and idade < float(self.c.get("sem_telemetria_s", 60))
        if ctx.gemeo and fresco:
            for al in ctx.gemeo.get("alarmes") or []:
                if al.get("codigo") in self.c.get("codigos_gemeo", []):
                    add(al["codigo"], "critico", al["msg"], True)
        if rd.get("saida") and not fresco:
            add("SEM_TELEMETRIA", "critico" if self.c.get("acao_sem_telemetria") == "desligar" else "atencao",
                f"fonte ligada sem telemetria do ESP32 há {idade:.0f} s" if idade else "fonte ligada sem telemetria do ESP32",
                self.c.get("acao_sem_telemetria") == "desligar")
        if rd.get("protecao") not in (None, "nenhuma"):
            add("RD_PROTECAO", "critico", f"RD6018 em proteção {rd['protecao']}", True)
        if _f(rd.get("i_out")) is not None and rd["i_out"] > float(self.al.get("iin_max_a", 0.35)):
            add("IIN_MAX", "critico", f"RD6018: {rd['i_out']:.3f} A acima de {self.al.get('iin_max_a', 0.35)} A", True)
        at = inst.get("atorch") or {}
        if _f(at.get("t_c")) is not None and at["t_c"] > float(self.c.get("atorch_t_max_c", 80)):
            add("ATORCH_TEMP", "critico", f"Atorch a {at['t_c']} °C (limite {self.c.get('atorch_t_max_c', 80)} °C)", True)
        if at.get("conectado") and at.get("transporte") == "hid" and not at.get("isolado_usb") and (_f(at.get("v")) or 0) > 1:
            add("ATORCH_USB_SEM_ISOLADOR", "atencao", "Atorch alimentada com a USB sem isolador: o GND da USB é o A− (Iout medida a menos)", False)
        rcfg = _f(self.sv.b.get("atorch", {}).get("r_cr_ohm"))
        if at.get("conectado") and at.get("modo") and rcfg and (at["modo"] != "CR" or abs((_f(at.get("setpoint")) or 0) - rcfg) > 0.01 * rcfg):
            add("ATORCH_AJUSTE", "atencao", f"Atorch em {at['modo']} {at.get('setpoint')} (ensaio pede CR {rcfg:g} Ω)", False)
        # resistência vista V/I (Atorch ou, sem ela, saída J2 pela placa): vale em qualquer transporte, inclusive BLE,
        # que não lê o Rs ajustado. Muito abaixo do ensaio (ex.: Rs = 5 Ω) → corta a fonte; desvio persistente → atenção
        vt = ir.carga_vital(at, (ctx.gemeo or {}).get("med"), rcfg) if rcfg else {}
        r = _f(vt.get("r_eq_ohm"))
        # só com tensão na carga (> 5 V): com o conversor desligado, o zero da corrente da Atorch (~0,01 A) dava V/I ≈ 0 Ω
        # e disparava o intertravamento à toa (2026-11-10, 04:32)
        if r is not None and (_f(vt.get("i")) or 0) > 0.01 and (_f(vt.get("v")) or 0) > 5.0:
            if r < float(self.c.get("r_vista_min_frac", 0.5)) * rcfg:
                add("CARGA_R_BAIXA", "critico", f"carga vista {r:.1f} Ω, abaixo de {self.c.get('r_vista_min_frac', 0.5)} × {rcfg:g} Ω: confira o Rs da Atorch", True)
            elif vt.get("ok") is False:
                self.t_rdesvio = getattr(self, "t_rdesvio", None) or agora()
                if agora() - self.t_rdesvio > float(self.c.get("r_vista_persist_s", 10)):
                    add("CARGA_R_VISTA", "atencao", f"carga vista {r:.1f} Ω ≠ CR {rcfg:g} Ω ajustado (±5 %) há mais de {self.c.get('r_vista_persist_s', 10)} s", False)
            else:
                self.t_rdesvio = None
        else:
            self.t_rdesvio = None
        for nome, d in inst.items():
            if d.get("_ativo") and (d.get("idade_s") is None or d["idade_s"] > float(self.c.get("instrumento_mudo_s", 15))):
                add(f"COM_{nome.upper()}", "atencao", f"{nome}: sem leitura recente", False)
        self.ativos = a
        if self.atuar and self.estado == "armado" and any(x["desliga"] for x in a):
            self.disparar([x for x in a if x["desliga"]])
        if self.estado == "disparado":
            a.append({"codigo": "INTERTRAVAMENTO", "nivel": "critico",
                      "msg": f"intertravamento disparado: {self.ultimo['motivo']} — rearmar no painel", "desliga": False})
        return a

    def disparar(self, causas):
        motivo = "; ".join(x["msg"] for x in causas)
        self.estado = "disparado"; self.ultimo = {"t_unix": agora(), "motivo": motivo}
        self.sv.evento("intertravamento", "disparo", motivo)
        try:
            self.sv.inst_obj["rd6018"].saida(False); self.sv.evento("intertravamento", "rd6018 saída", "desligada")
        except Exception as e:                                # noqa: BLE001
            self.sv.evento("intertravamento", "rd6018 saída", f"FALHA ao desligar: {e}")
        def carga():
            time.sleep(float(self.c.get("atraso_carga_s", 5)))
            try:
                self.sv.inst_obj["atorch"].carga(False); self.sv.evento("intertravamento", "atorch carga", "desligada")
            except Exception as e:                            # noqa: BLE001
                self.sv.evento("intertravamento", "atorch carga", f"FALHA ao desligar: {e}")
        if "atorch" in self.sv.inst_obj:
            threading.Thread(target=carga, daemon=True).start()

    def rearmar(self):
        crit = [x for x in self.ativos if x["desliga"]]
        if crit:
            raise ValueError("condição de disparo ainda ativa: " + "; ".join(x["msg"] for x in crit))
        self.estado = "armado" if self.atuar else "desativado"


class ServicoBorda:
    def __init__(self, cfg, emular: set[str]):
        self.cfg = cfg; b = cfg["bancada"]; self.b = b; self.dut = cfg.get("dut_id", "DUT01")
        pre = cfg["mqtt"].get("prefixo", "rdtcond")
        self.t_painel, self.t_forma = f"{pre}/{self.dut}/painel", f"{pre}/{self.dut}/osc/forma"
        self.t_cmd, self.t_resp = f"{pre}/{self.dut}/bancada/comando", f"{pre}/{self.dut}/bancada/resposta"
        self.t_gemeo = f"{pre}/{self.dut}/gemeo"; self.t_osc = f"{pre}/{self.dut}/osc/medidas"
        self.t_forno, self.t_cmd_esp = f"{pre}/{self.dut}/forno", f"{pre}/{self.dut}/comando"; self.root = ROOT; self.seq_ok = False
        self.ctx = Contexto(); self.inst_obj = {}; self.leituras = {}; self.t_leitura = {}; self.erro = {}
        self.conf = ir.Confiabilidade(b.get("confiabilidade", {}))
        # 2026-11-20: catálogo de eventos e ações (manutenção preditiva), mostrado no painel em formato único
        self.catalogo = ir.carregar_catalogo(b.get("catalogo_manutencao", ROOT / "twin" / "catalogo_manutencao.yaml"))
        dreg = ROOT / b.get("registro", {}).get("dir", "data/experimental/bancada"); dreg.mkdir(parents=True, exist_ok=True)
        self.dreg = dreg; self.fh_ev = open(dreg / "eventos_bancada.csv", "a", newline="", encoding="utf-8")
        self.w_ev = csv.writer(self.fh_ev)
        if self.fh_ev.tell() == 0:
            self.w_ev.writerow(["t_iso", "t_unix", "origem", "acao", "resultado"])
        self.dia = None; self.fh_dia = None
        self.laco = asyncio.new_event_loop()
        threading.Thread(target=self.laco.run_forever, daemon=True, name="ble").start()
        for nome in ("rd6018", "atorch", "owon", "osc"):
            c = b.get(nome, {})
            if not c.get("ativo", True):
                continue
            try:
                self.inst_obj[nome] = self._criar(nome, c, nome in emular or "todos" in emular)
            except Exception as e:                            # noqa: BLE001
                self.erro[nome] = f"não conectado: {e}"; print(f"[borda] {nome}: {e}")
        self.inter = Intertravamento(b.get("intertravamento", {}), cfg.get("alarmes", {}), self)
        self.mqtt = MQTTClient(f"rdtcond-borda-{self.dut}", cfg["mqtt"]["host"], int(cfg["mqtt"]["port"]))
        self.mqtt.on_message = self.on_msg
        self.mqtt.subscribe(self.t_gemeo, 0); self.mqtt.subscribe(self.t_cmd, 1); self.mqtt.subscribe(self.t_forno, 1)
        self.prog = ProgramaEstresse(self)
        self.forma = None; self.t_forma_pub = 0.0; self.osc_config = None
        self.osc_pausa = False; self.hant_ativo = False; self.hant_fase = ""; self.hant_msg = None   # energia do Hantek (relé no ESP32)

    def _criar(self, nome, c, emular):
        if emular:
            return {"rd6018": EmuRD, "atorch": EmuAtorch, "owon": EmuOwon, "osc": EmuOsc}[nome](c, self.ctx)
        if nome == "rd6018":
            return RD6018(c)
        if nome == "atorch":
            tr = c.get("transporte", "ble")
            return AtorchHID(c) if tr == "hid" else (AtorchUSB(c) if tr == "usb" else AtorchBLE(c, self.laco))
        if nome == "owon":
            return OwonBLE(c, self.laco)
        return HantekUSB(c) if c.get("driver", "tek") == "hantek" else TekUSBTMC(c)

    # ------------------------------------------------------------------ registro
    def evento(self, origem, acao, resultado):
        t = agora(); self.w_ev.writerow([datetime.fromtimestamp(t).isoformat(timespec="seconds"), f"{t:.3f}", origem, acao, resultado])
        self.fh_ev.flush(); print(f"[borda] {origem}: {acao} → {resultado}")

    def _gravar(self, p):
        d = datetime.now().strftime("%Y%m%d")
        if d != self.dia:
            if self.fh_dia:
                self.fh_dia.close()
            f = self.dreg / f"BANCADA_{d}.csv"; novo = not f.exists()
            self.fh_dia = open(f, "a", newline="", encoding="utf-8"); self.w_dia = csv.writer(self.fh_dia); self.dia = d
            if novo:
                self.w_dia.writerow(["t_unix", "run", "rd_v_set", "rd_i_set", "rd_v_out", "rd_i_out", "rd_p_out", "rd_protecao",
                                     "rd_modo", "rd_saida", "at_v", "at_i", "at_p", "at_t_c", "at_carga", "owon_valor",
                                     "owon_unidade", "osc_fsw_hz", "osc_duty", "osc_sw_pk2pk_v", "osc_sw_max_v",
                                     "osc_ripple_vpp_v", "intertravamento", "estado_rdt"])
        i = p["inst"]; rd, at, ow = i.get("rd6018", {}), i.get("atorch", {}), i.get("owon", {})
        om = (i.get("osc", {}) or {}).get("medidas", {}) or {}
        mv = lambda k: (om.get(k) or {}).get("valor")
        self.w_dia.writerow([f"{p['t_unix']:.3f}", p.get("run"), rd.get("v_set"), rd.get("i_set"), rd.get("v_out"), rd.get("i_out"),
                             rd.get("p_out"), rd.get("protecao"), rd.get("modo"), rd.get("saida"), at.get("v"), at.get("i"),
                             at.get("p"), at.get("t_c"), at.get("carga_ligada"), ow.get("valor"), ow.get("unidade"),
                             mv("fsw_hz"), mv("duty"), mv("sw_pk2pk_v"), mv("sw_max_v"), mv("ripple_vpp_v"),
                             p["intertravamento"]["estado"], (p.get("conf") or {}).get("estado")])
        self.fh_dia.flush()

    def _sessao(self, tipo, corpo):
        """Sessão completa para reproduzir o painel em casa, sem bancada nem Raspberry:
        data/experimental/bancada/SESSAO_<AAAAMMDD>_<HHMMSS>.jsonl.gz, uma linha {"tipo": painel|forma, "dados": …} por
        mensagem (painel 1 Hz, forma a cada captura). Abrir em twin/nodered/painel_reproducao.html."""
        import gzip
        try:
            d = datetime.now().strftime("%Y%m%d")
            if d != getattr(self, "sessao_dia", None):
                if getattr(self, "fh_sessao", None): self.fh_sessao.close()
                # um arquivo por início do Edge (e por dia): um gzip interrompido no meio não estraga o seguinte
                self.fh_sessao = gzip.open(self.dreg / f"SESSAO_{d}_{datetime.now():%H%M%S}.jsonl.gz", "wt", encoding="utf-8")
                self.sessao_dia = d
                self.n_sessao = 0
            self.fh_sessao.write(f'{{"tipo": "{tipo}", "dados": {corpo}}}\n'); self.n_sessao += 1
            if self.n_sessao % 30 == 0: self.fh_sessao.flush()      # no máximo ~30 s perdidos se faltar energia
        except OSError as e:
            self.erro["sessao"] = str(e)

    # ------------------------------------------------------------------ MQTT
    def on_msg(self, topic, payload):
        if topic == self.t_gemeo:
            try:
                st = json.loads(payload.decode("utf-8"))
            except Exception:                                 # noqa: BLE001
                return
            with self.ctx.lock:
                self.ctx.gemeo = st; self.ctx.t_gemeo = agora()
        elif topic == self.t_forno:
            try:
                self.ctx.forno = json.loads(payload.decode("utf-8")); self.ctx.t_forno = agora()
            except Exception:                                 # noqa: BLE001
                return
        elif topic == self.t_cmd:
            threading.Thread(target=self.comando, args=(payload,), daemon=True).start()

    def comando(self, payload):
        """Comando remoto validado no Edge: {"alvo","acao","valor","usuario"}."""
        try:
            c = json.loads(payload.decode("utf-8")); alvo, acao, valor = c.get("alvo"), c.get("acao"), c.get("valor")
        except Exception:                                     # noqa: BLE001
            return
        lim = self.b.get("comandos_remotos", {}); quem = c.get("usuario", "painel")
        try:
            if not lim.get("habilitado", False):
                raise PermissionError("comandos remotos desabilitados na configuração do Edge")
            if alvo == "intertravamento" and acao == "rearmar":
                self.inter.rearmar(); res = "rearmado"
            elif alvo == "rd6018" and acao in ("v_set", "i_set"):
                lo, hi = lim.get("rd6018", {}).get(acao, [None, None]); v = float(valor)
                if lo is None or not (lo <= v <= hi):
                    raise ValueError(f"{acao} = {v} fora da faixa permitida [{lo}, {hi}]")
                getattr(self.inst_obj["rd6018"], acao)(v); res = f"{acao} = {v}"
            elif alvo == "rd6018" and acao in ("ovp_set", "ocp_set"):
                # D01 (2026-12-09): proteções da RD6018 pelo painel. Faixas padrão: OVP 51-60 V (o programa sobe a 50 V; abaixo de 51 V
                # a própria proteção desarmaria o ensaio) e OCP 0,40-4,0 A; podem ser mudadas em comandos_remotos.rd6018.
                lo, hi = lim.get("rd6018", {}).get(acao, [51.0, 60.0] if acao == "ovp_set" else [0.40, 4.0]); v = float(valor)
                if not (lo <= v <= hi):
                    raise ValueError(f"{acao} = {v} fora da faixa permitida [{lo}, {hi}]")
                rdl = (self.leituras.get("rd6018") or {})
                if rdl.get("saida"):
                    raise PermissionError("proteção da fonte só com a saída desligada")
                obj = self.inst_obj["rd6018"]; getattr(obj, acao)(v)
                rb = obj.ler()
                res = f"{acao} = {v} (lido na RD6018: OVP {rb.get('ovp_v')} V, OCP {rb.get('ocp_a')} A)"
            elif alvo == "osc":
                cfg = lim.get("osc", {})
                if not cfg.get("habilitado", False):
                    raise PermissionError("ajustes do osciloscópio pela rede desabilitados (comandos_remotos.osc)")
                obj = self.inst_obj.get("osc")
                if obj is None or not hasattr(obj, "configurar"):
                    raise PermissionError("osciloscópio sem suporte a ajustes remotos")
                fx = cfg.get("faixas", {}).get(acao[4:] if acao[:2] == "ch" else acao)
                if fx is not None:
                    if isinstance(fx[0], str):
                        if str(valor) not in fx:
                            raise ValueError(f"{acao} = {valor} fora das opções {fx}")
                    elif not (fx[0] <= float(valor) <= fx[1]):
                        raise ValueError(f"{acao} = {valor} fora da faixa [{fx[0]}, {fx[1]}]")
                res = f"{acao} = {valor} (lido no aparelho: {obj.configurar(acao, valor)})"
                self.osc_config = obj.config()
            elif alvo in ("rd6018", "atorch") and acao in ("saida", "carga"):
                if not lim.get(alvo, {}).get(acao, False):
                    raise PermissionError(f"{alvo}.{acao} não permitido remotamente")
                on = bool(valor)
                if on and self.inter.estado == "disparado":
                    raise PermissionError("intertravamento disparado: rearme antes de ligar")
                if on and alvo == "rd6018":
                    fresca = float(lim.get("exigir_telemetria_fresca_s", 10))
                    if not self.ctx.t_gemeo or agora() - self.ctx.t_gemeo > fresca:
                        raise PermissionError("sem telemetria recente do ESP32: não ligo a fonte sem monitorar Tcase")
                obj = self.inst_obj[alvo]
                if alvo == "rd6018":
                    conf = obj.saida(on); res = f"saida {'ligada' if on else 'desligada'}" + (f" · {conf}" if isinstance(conf, str) else "")
                else:
                    conf = obj.carga(on); res = f"carga {'ligada' if on else 'desligada'}" + (f" · {conf}" if isinstance(conf, str) else "")
            elif alvo == "atorch" and acao in ("modo", "setpoint", "v_corte"):
                fx = lim.get("atorch", {}).get(acao)
                if not fx:
                    raise PermissionError(f"atorch.{acao} não permitido remotamente")
                if isinstance(fx[0], str):
                    if str(valor).upper() not in fx: raise ValueError(f"{acao} = {valor} fora das opções {fx}")
                elif not (fx[0] <= float(valor) <= fx[1]):
                    raise ValueError(f"{acao} = {valor} fora da faixa [{fx[0]}, {fx[1]}]")
                rd = (self.leituras.get("rd6018") or {})
                vout = _f(((self.ctx.gemeo or {}).get("med") or {}).get("vout_v")) or 0.0
                if rd.get("saida") or vout > 5.0:            # mudar o modo desliga a carga: nunca com o conversor energizado
                    raise PermissionError("ajuste da carga só com a fonte desligada e V_out < 5 V")
                obj = self.inst_obj.get("atorch")
                if obj is None or not hasattr(obj, "ajustar"):
                    raise PermissionError("Atorch sem suporte a ajustes remotos (só pela USB HID)")
                res = obj.ajustar(acao, valor)
            elif alvo == "programa" and acao in ("iniciar", "parar"):
                if not lim.get("programa", False):
                    raise PermissionError("programa de estresse desabilitado (comandos_remotos.programa)")
                res = self.prog.iniciar(quem) if acao == "iniciar" else self.prog.parar(quem)
            elif alvo == "hantek" and acao in ("energia", "ciclar"):
                ch = lim.get("hantek", {}) or {}
                if not (ch.get("habilitado", False) if isinstance(ch, dict) else bool(ch)):
                    raise PermissionError("energia do Hantek pelo painel desabilitada (comandos_remotos.hantek)")
                seg = int(ch.get("ciclo_s", 12)) if isinstance(ch, dict) else 12
                if getattr(self, "seq_ativa", False) and not (acao == "energia" and str(valor).lower() in ("on", "1", "ligar")):
                    raise PermissionError("há uma sequência de ligar/desligar em andamento: espere terminar")
                v = str(valor).lower()
                if acao == "energia" and v in ("on", "1", "ligar"):
                    if self.hant_ativo:                       # uma rotina está esperando o religamento: só manda o ESP32 religar
                        self._hant_enviar("LIGAR", quem); res = "religar enviado ao ESP32; a rotina em andamento reconecta o osciloscópio"
                    else:
                        threading.Thread(target=self._hant_rotina, args=(quem, "LIGAR", False), daemon=True).start()
                        res = "religando o Hantek e reconectando; cada passo aparece nos eventos"
                elif acao == "energia":
                    if self.hant_ativo: raise PermissionError("já há uma rotina de energia do Hantek em andamento")
                    threading.Thread(target=self._hant_rotina, args=(quem, "CORTAR", False), daemon=True).start()
                    res = "cortando a energia do Hantek (religa sozinho em até 120 s); passos nos eventos"
                else:
                    if self.hant_ativo: raise PermissionError("já há uma rotina de energia do Hantek em andamento")
                    completo = v == "completo"
                    threading.Thread(target=self._hant_rotina, args=(quem, f"CICLO {seg}", completo), daemon=True).start()
                    res = ("ciclo completo iniciado: desliga a bancada, reinicia o Hantek, reconecta e religa a bancada; passos nos eventos"
                           if completo else f"ciclo de {seg} s iniciado (a bancada precisa estar desligada); passos nos eventos")
            elif alvo == "bancada" and acao in ("ligar_tudo", "desligar_tudo"):
                if not lim.get("bancada", {}).get("sequencias", False):
                    raise PermissionError("sequências de ligar/desligar desabilitadas (comandos_remotos.bancada.sequencias)")
                if getattr(self, "seq_ativa", False):
                    raise PermissionError("já há uma sequência em andamento")
                if self.hant_ativo:
                    raise PermissionError("rotina de energia do Hantek em andamento: espere terminar")
                if acao == "ligar_tudo" and self.inter.estado == "disparado":
                    raise PermissionError("intertravamento disparado: rearme antes de ligar")
                threading.Thread(target=self._sequencia, args=(acao == "ligar_tudo", quem), daemon=True).start()
                res = "sequência iniciada; cada passo aparece nos eventos"
            else:
                raise ValueError(f"comando desconhecido {alvo}.{acao}")
            ok = True
        except Exception as e:                                # noqa: BLE001
            ok, res = False, f"recusado: {e}"
        self.evento(f"comando ({quem})", f"{alvo}.{acao}={valor}", res)
        self.mqtt.publish(self.t_resp, json.dumps({"ok": ok, "msg": res, "alvo": alvo, "acao": acao, "t_unix": agora()}), qos=1)

    def _sequencia(self, ligar: bool, quem: str):
        """Ordem segura (comissionamento de 10/11/2026). Ligar: gerador (PWM) → carga → espera a carga → fonte 48 V.
        Desligar: fonte → espera V_out < 5 V (até 30 s, o capacitor descarrega pela carga) → carga → gerador.
        Para no primeiro passo que falhar; cada passo vira evento e resposta."""
        self.seq_ativa = True
        def passo(txt, fn, aviso=False):
            try:
                r = fn(); self.evento(f"sequência ({quem})", txt, f"ok{' · ' + r if isinstance(r, str) else ''}"); return True
            except Exception as e:                            # noqa: BLE001
                if aviso:                                     # passo que não bloqueia: só registra
                    self.evento(f"sequência ({quem})", txt, f"não confirmado ({e}): confira no aparelho"); return True
                self.evento(f"sequência ({quem})", txt, f"FALHOU: {e}")
                self.mqtt.publish(self.t_resp, json.dumps({"ok": False, "msg": f"sequência parada em '{txt}': {e}",
                                                           "alvo": "bancada", "acao": "ligar_tudo" if ligar else "desligar_tudo",
                                                           "t_unix": agora()}), qos=1)
                return False
        osc, at, rd = self.inst_obj.get("osc"), self.inst_obj.get("atorch"), self.inst_obj.get("rd6018")
        vout = lambda: _f(((self.ctx.gemeo or {}).get("med") or {}).get("vout_v"))
        try:
            if ligar:
                if osc:                                       # o gerador não bloqueia a sequência: se o firmware não
                    passo("gerador do osciloscópio: ligar", lambda: osc.configurar("gerador", "ON"), aviso=True)
                ok = passo("carga Atorch: ligar", lambda: at.carga(True)) if at else True
                if ok:
                    time.sleep(2.0)
                    def fonte():
                        fresca = float(self.b.get("comandos_remotos", {}).get("exigir_telemetria_fresca_s", 10))
                        if not self.ctx.t_gemeo or agora() - self.ctx.t_gemeo > fresca:
                            raise PermissionError("sem telemetria recente do ESP32")
                        if self.inter.estado == "disparado":
                            raise PermissionError("intertravamento disparado")
                        rd.saida(True)
                    ok = passo("fonte RD6018: ligar 48 V", fonte) if rd else False
                    if ok and at:
                        def confirma_carga():                 # 2026-11-12: a Atorch nem sempre responde ao comando sem tensão
                            t0 = agora()
                            while agora() - t0 < 8.0:
                                d = at.ler() or {}
                                if (d.get("v") or 0) > 5.0 and (d.get("i") or 0) > 0.05:
                                    return f"carga conduzindo: {d['i'] * 1000:.0f} mA com {d['v']:.1f} V"
                                time.sleep(0.5)
                            rd.saida(False)
                            raise IOError("a carga não conduziu em 8 s depois da fonte: RD6018 desligada; ligue a carga no botão e repita")
                        ok = passo("carga Atorch: confirmar pela corrente", confirma_carga)
            else:
                ok = passo("fonte RD6018: desligar", lambda: rd.saida(False)) if rd else True
                t = agora()
                while agora() - t < 30 and (vout() or 0) > 5.0:
                    time.sleep(1.0)
                self.evento(f"sequência ({quem})", "espera da descarga", f"V_out = {vout()} V")
                ok = (passo("carga Atorch: desligar", lambda: at.carga(False)) if at else True) and ok
                if osc:
                    passo("gerador do osciloscópio: desligar", lambda: osc.configurar("gerador", "OFF"), aviso=True)
            if ok:
                self.mqtt.publish(self.t_resp, json.dumps({"ok": True, "msg": f"sequência concluída: tudo {'ligado' if ligar else 'desligado'}",
                                                           "alvo": "bancada", "acao": "ligar_tudo" if ligar else "desligar_tudo",
                                                           "t_unix": agora()}), qos=1)
            self.seq_ok = bool(ok)
            if osc: self.osc_config = osc.config()
        finally:
            self.seq_ativa = False

    # ------------------------------------------------------------------ energia do Hantek (relé no ESP32, firmware 1.11.0)
    def _hant_enviar(self, valor: str, quem: str):
        self.mqtt.publish(self.t_cmd_esp, json.dumps({"cmd": "hantek", "valor": valor, "usuario": quem}), qos=1)

    def _hant_estado(self):
        f = self.ctx.forno or {}
        return f.get("hant"), float(f.get("t_unix") or 0.0)

    def _hant_espera(self, quer: int, t_cmd: float, limite_s: float) -> bool:
        t = agora()
        while agora() - t < limite_s:
            h, tu = self._hant_estado()
            if h == quer and tu > t_cmd:
                return True
            time.sleep(0.5)
        return False

    def _hant_guardas(self):
        """Corte de energia só com a DUT desenergizada: o gerador do Hantek é quem gera o PWM do conversor."""
        fresca = float(self.b.get("comandos_remotos", {}).get("exigir_telemetria_fresca_s", 10))
        if not self.ctx.t_gemeo or agora() - self.ctx.t_gemeo > fresca:
            raise PermissionError("sem telemetria recente do ESP32")
        med = (self.ctx.gemeo or {}).get("med") or {}
        vin, vout = _f(med.get("vin_v")), _f(med.get("vout_v"))
        if vin is None or vin >= 5.0:
            raise PermissionError(f"DUT energizada (Vin = {vin} V): use Desligar tudo antes")
        if vout is not None and vout >= 5.0:
            raise PermissionError(f"saída ainda com {vout:.1f} V: espere descarregar")
        if (self.leituras.get("rd6018") or {}).get("saida"):
            raise PermissionError("saída da RD6018 ligada: use Desligar tudo antes")
        h, tu = self._hant_estado()
        if h is None:
            raise PermissionError("o ESP32 não informa o relé do Hantek (firmware 1.11.0 gravado e ponte reiniciada?)")
        if agora() - tu > 150:
            raise PermissionError("sem mensagem recente do ESP32 do forno")

    @staticmethod
    def _hant_igual(a, b) -> bool:
        try:
            x, y = float(a), float(b)
            return abs(x - y) <= 1e-3 * max(1.0, abs(y))
        except (TypeError, ValueError):
            return str(a).strip().upper() == str(b).strip().upper()

    def _hant_reconectar(self, antes, quem: str) -> bool:
        """Espera o Hantek reaparecer na USB, recria o objeto, restaura os ajustes de antes do corte e confere o gerador.
        Devolve False se o gerador (frequência/duty) voltou diferente: a bancada fica DESLIGADA e o operador precisa ajustar."""
        import usb.core
        ev = lambda t, *r: self.evento(f"hantek ({quem})", t, " · ".join(str(x) for x in r))
        c = self.b.get("osc", {}); t0 = agora()
        while agora() - t0 < 90:
            if usb.core.find(idVendor=0x049F, idProduct=0x505E) is not None:
                break
            time.sleep(1.0)
        else:
            raise IOError("o Hantek não reapareceu na USB em 90 s (energia, cabo ou aparelho)")
        ev("USB", f"Hantek reapareceu em {agora() - t0:.0f} s")
        time.sleep(4.0)                                           # o aparelho ainda inicializa o firmware
        novo, ultimo = None, None
        for _ in range(6):
            try:
                novo = self._criar("osc", c, False); break
            except Exception as e:                                # noqa: BLE001
                ultimo = e; time.sleep(5.0)
        if novo is None:
            raise IOError(f"Hantek na USB, mas sem resposta: {ultimo}")
        antigo = self.inst_obj.get("osc"); self.inst_obj["osc"] = novo
        try:
            if antigo is not None: antigo.uu.dispose_resources(antigo.d)   # noqa: E701
        except Exception:                                         # noqa: BLE001
            pass
        self.erro.pop("osc", None); self.osc_falhas = 0
        ev("conexão", f"osciloscópio reconectado: {novo.idn}")
        ok = True
        if antes:
            depois = novo.config()
            ordem = ["ch1_sonda", "ch2_sonda", "ch1_escala", "ch2_escala", "ch1_offset", "ch2_offset", "ch1_acopl", "ch2_acopl",
                     "ch1_tela", "ch2_tela", "base_tempo", "atraso", "trig_fonte", "trig_nivel", "trig_varredura", "gerador_amp", "gerador_offset"]
            for k in ordem:
                a, d = antes.get(k), depois.get(k)
                if a is None or d is None:
                    continue
                if k.endswith("_tela"):
                    a = 1 if str(a).strip().upper() in ("1", "1.0", "ON", "TRUE") else 0
                    d = 1 if str(d).strip().upper() in ("1", "1.0", "ON", "TRUE") else 0
                if self._hant_igual(a, d):
                    continue
                try:
                    lido = novo.configurar(k, a); ev("ajuste restaurado", k, f"{d} → {a} (lido: {lido})")
                except Exception as e:                            # noqa: BLE001
                    ev("ajuste restaurado", k, f"FALHOU: {e}"); ok = False
            for k, tol in (("gerador_freq", 1e-3), ("gerador_duty", 1e-2)):   # sem comando remoto para estes dois
                a, d = antes.get(k), depois.get(k)
                if a is not None and d is not None and not self._hant_igual(a, d):
                    ev("gerador", f"{k} voltou diferente: antes {a}, agora {d}", "AJUSTE NO APARELHO ANTES DE LIGAR A BANCADA"); ok = False
            if str(depois.get("gerador", "")).strip().upper() in ("1", "ON", "1.0"):
                novo.configurar("gerador", "OFF"); ev("gerador", "saída do gerador estava ligada depois do reinício", "desligada")
        try: novo.configurar("aquisicao", "RUN")
        except Exception: pass                                    # noqa: E701,BLE001
        self.osc_config = novo.config()
        return ok

    def _hant_rotina(self, quem: str, cmd: str, completo: bool):
        """cmd: 'CORTAR' | 'LIGAR' | 'CICLO n'. completo: Desligar tudo antes e Ligar tudo depois (se estava ligada)."""
        ev = lambda t, r: self.evento(f"hantek ({quem})", t, r)
        resp = lambda ok, msg: self.mqtt.publish(self.t_resp, json.dumps({"ok": ok, "msg": msg, "alvo": "hantek", "acao": "ciclar" if cmd.startswith("CICLO") else "energia", "t_unix": agora()}), qos=1)
        self.hant_ativo = True; self.hant_msg = None; religar = False
        try:
            if completo:
                med = (self.ctx.gemeo or {}).get("med") or {}
                religar = bool((self.leituras.get("rd6018") or {}).get("saida")) or (_f(med.get("vin_v")) or 0) >= 5.0
                if religar:
                    self.hant_fase = "desligando a bancada"
                    self._sequencia(False, quem)
                    if not self.seq_ok:
                        raise IOError("Desligar tudo não concluiu: nada foi cortado")
            antes = None
            if not cmd.startswith("LIGAR"):
                self.hant_fase = "conferindo a bancada"; self._hant_guardas()
                osc = self.inst_obj.get("osc")
                try: antes = osc.config() if osc is not None else None
                except Exception: antes = None                    # noqa: E701,BLE001
                antes = antes if antes and any(v is not None for v in antes.values()) else self.osc_config
                self.osc_pausa = True; time.sleep(1.0)
                t_cmd = agora(); self.hant_fase = "cortando a energia"
                self._hant_enviar(cmd, quem)
                if not self._hant_espera(0, t_cmd, 10):
                    raise IOError("o ESP32 não confirmou o corte (recusou por Vin, ou ponte/firmware sem o relé)")
                ev("energia", "cortada (relé do ESP32 confirmou)")
                self.hant_fase = "aguardando o religamento"
                s = int(cmd.split()[1]) if cmd.startswith("CICLO") else 120
                if not self._hant_espera(1, t_cmd, s + 20):
                    raise IOError("o ESP32 não confirmou o religamento")
            else:
                self.osc_pausa = True; t_cmd = agora(); self.hant_fase = "religando"
                self._hant_enviar("LIGAR", quem)
                if not self._hant_espera(1, t_cmd, 15):
                    raise IOError("o ESP32 não confirmou a energia do Hantek")
                antes = self.osc_config
            ev("energia", "restaurada (relé confirmou)")
            self.hant_fase = "reconectando o osciloscópio"
            gerador_ok = self._hant_reconectar(antes, quem)
            if not (self._osc_thr_vivo()):
                self._osc_thr = threading.Thread(target=self._ler_osc, daemon=True); self._osc_thr.start()
            self.osc_pausa = False
            if not gerador_ok:
                resp(False, "Hantek reiniciado e reconectado, mas há ajustes que não voltaram: veja os eventos; bancada deixada DESLIGADA")
                return
            if completo and religar:
                if self.inter.estado == "disparado":
                    resp(False, "Hantek reiniciado e reconectado; a bancada NÃO foi religada porque o intertravamento está disparado"); return
                self.hant_fase = "religando a bancada"; time.sleep(3.0)
                self._sequencia(True, quem)
                resp(bool(self.seq_ok), "Hantek reiniciado, reconectado e bancada religada" if self.seq_ok else "Hantek reiniciado e reconectado; Ligar tudo falhou: veja os eventos")
            else:
                resp(True, "Hantek com energia e reconectado; ajustes de antes do corte conferidos. A bancada continua como estava")
        except Exception as e:                                    # noqa: BLE001
            ev("rotina", f"FALHOU: {e}")
            try: self._hant_enviar("LIGAR", quem)                 # nunca deixa o Hantek sem energia por causa de uma falha
            except Exception: pass                                # noqa: E701,BLE001
            self.hant_msg = str(e)
            resp(False, f"energia do Hantek: {e}")
        finally:
            self.osc_pausa = False; self.hant_ativo = False; self.hant_fase = ""

    def _osc_thr_vivo(self) -> bool:
        t = getattr(self, "_osc_thr", None)
        return t is not None and t.is_alive()

    # ------------------------------------------------------------------ laço
    def _ler_instrumentos(self):
        while True:
            for nome, obj in list(self.inst_obj.items()):
                if nome == "osc":
                    continue
                try:
                    d = obj.ler()
                    if d:
                        t = getattr(obj, "t_ult", None) if isinstance(obj, (BleBase, AtorchUSB, AtorchHID)) else agora()
                        self.leituras[nome] = d; self.t_leitura[nome] = t; self.erro.pop(nome, None)
                except Exception as e:                        # noqa: BLE001
                    self.erro[nome] = str(e)
            time.sleep(1.0)

    def _ler_osc(self):
        c = self.b.get("osc", {}); per, perf = float(c.get("periodo_s", 2)), float(c.get("forma_periodo_s", 10))
        t_f = 0.0
        while True:
            if self.osc_pausa:                                # energia do Hantek cortada ou reconectando: não lê
                time.sleep(per); continue
            obj = self.inst_obj.get("osc")
            try:
                if c.get("medidas_automaticas", True):
                    med = obj.medidas()
                else:                                         # tabela desligada na tela: tudo vem da última forma
                    est = ((self.forma or {}).get("meta") or {}).get("estat", {}) if self.forma and agora() - self.forma["t_unix"] < 30 else {}
                    med = {}
                    for m in lista_medidas(c):
                        ch = str(m["canal"]).upper(); v = (est.get(ch) or {}).get(str(m["tipo"]).upper())
                        med[m["nome"]] = {"valor": v, "canal": m["canal"], "tipo": m["tipo"], "fonte": "forma de onda"}
                # f_sw e duty de comando vêm do V_GS da última forma de onda (≤ 30 s) sempre que ela existe: a medida
                # automática do Hantek sobre o SW em DCM pega o ringing (25 MHz, duty 60 %) ou falha com canal cortado.
                # O valor do aparelho fica guardado em "valor_osc" para auditoria.
                vg = ((self.forma or {}).get("meta") or {}).get("vgs") if self.forma and agora() - self.forma["t_unix"] < 30 else None
                sat = max((((self.forma or {}).get("meta") or {}).get("saturado") or {}).values() or [0])
                if sat > 0.05:                                    # canal cortado: V_GS e medida automática não valem
                    vg = None
                    for k in ("fsw_hz", "duty"):
                        if k in med:
                            med[k] = dict(med[k], valor=None, valor_osc=med[k].get("valor"), fonte=f"canal cortado na tela ({sat:.0%}): ajuste o V/div ou a chave 1×/10× da ponta")
                if "fsw_hz" in med and isinstance(med["fsw_hz"].get("valor"), (int, float)) and not 1e3 <= med["fsw_hz"]["valor"] <= 2e6:
                    med["fsw_hz"] = dict(med["fsw_hz"], valor=None, valor_osc=med["fsw_hz"]["valor"], fonte="fora de 1 kHz–2 MHz: descartado")
                if vg:
                    for k in ("fsw_hz", "duty"):
                        if k in med and vg.get(k) is not None:
                            med[k] = dict(med[k], valor=vg[k], valor_osc=med[k].get("valor"), fonte="V_GS (forma de onda)")
                    med["vgs_alto_v"] = {"valor": vg["alto_v"], "canal": "CH1−CH2", "tipo": "forma"}
                self.leituras["osc"] = {"medidas": med, "idn": obj.idn, "familia": obj.familia, "modo": c.get("modo", "referencia")}
                self.t_leitura["osc"] = agora(); self.erro.pop("osc", None)
                try:                                              # para o gêmeo (ripple → ESR) e o registro do run
                    self.mqtt.publish(self.t_osc, json.dumps({"t_unix": self.t_leitura["osc"], "modo": c.get("modo", "referencia"),
                                                              "medidas": self.leituras["osc"]["medidas"]}, default=lambda o: None), qos=0)
                except Exception:                                 # noqa: BLE001
                    pass
                # 2026-11-13 (E10): o Hantek deixou de entregar a forma (:WAVeform:DATA:ALL? sem dados) depois de ~5 h;
                # cada tentativa custava até 2 × 8 × 4 s de timeout e a configuração (21 consultas) era relida a cada
                # forma, travando o laço por ~46 s ("osc: sem comunicação" 31 s a cada 46 s). Agora: configuração a cada
                # config_periodo_s, recuo exponencial depois de falhas da forma (até forma_recuo_max_s) e, após
                # forma_falhas_reset falhas seguidas, reset da USB do aparelho (não muda os ajustes nem o gerador).
                falhas = getattr(self, "osc_falhas", 0)
                espera_f = min(perf * (2 ** falhas), float(c.get("forma_recuo_max_s", 600))) if falhas else perf
                if agora() - t_f >= espera_f:
                    t_f = agora()
                    if hasattr(obj, "config") and agora() - getattr(self, "t_osc_cfg", 0.0) >= float(c.get("config_periodo_s", 60)):
                        self.t_osc_cfg = agora()
                        try:
                            self.osc_config = obj.config()
                        except Exception:                     # noqa: BLE001
                            pass
                    t_ini = agora()
                    try:
                        res = obj.forma(c.get("forma_canal", "CH1"), int(c.get("pontos", 600)))
                        self.osc_falhas = 0
                    except Exception as e:                    # noqa: BLE001 (sem forma de onda: as medidas seguem)
                        res = None; self.osc_falhas = falhas + 1
                        self.osc_forma_erro = f"{e} ({self.osc_falhas}ª falha seguida, {agora() - t_ini:.0f} s)"
                        if self.osc_falhas == int(c.get("forma_falhas_reset", 3)) and hasattr(obj, "reset_usb"):
                            try:
                                obj.reset_usb(); self.evento("osc", "forma de onda", f"{self.osc_falhas} falhas seguidas: USB do osciloscópio reiniciada")
                            except Exception as e2:           # noqa: BLE001
                                self.evento("osc", "forma de onda", f"reset da USB falhou: {e2}")
                    self.leituras["osc"]["forma_seg"] = round(agora() - t_ini, 1)
                    self.leituras["osc"]["forma_falhas"] = getattr(self, "osc_falhas", 0)
                    self.leituras["osc"]["forma_erro"] = getattr(self, "osc_forma_erro", None) if self.osc_falhas else None
                    self.t_leitura["osc"] = agora()       # o laço não travou: a comunicação está viva
                    if res is None:
                        time.sleep(per); continue
                    if isinstance(res, tuple):                # Tektronix/emulador: um canal
                        res = {"series": [{"canal": c.get("forma_canal", "CH1"), "nome": c.get("forma_canal", "CH1"),
                                           "t": res[0], "y": res[1]}], "meta": {}}
                    series = [{"canal": se["canal"], "nome": se["nome"],
                               "pontos": [{"x": round(ti * 1e6, 4), "y": round(yi, 3)} for ti, yi in zip(se["t"], se["y"])]}
                              for se in res["series"]]
                    self.forma = {"t_unix": t_f, "series": series, "meta": res.get("meta", {}),
                                  "canal": " · ".join(se["nome"] for se in series),
                                  "pontos": series[0]["pontos"] if series else []}
                    # registro para análise posterior: uma forma por minuto (padrão) em FORMAS_<AAAAMMDD>.jsonl
                    if t_f - getattr(self, "t_forma_grav", 0.0) >= float(c.get("forma_grava_s", 60)):
                        self.t_forma_grav = t_f
                        try:
                            with open(self.dreg / f"FORMAS_{datetime.fromtimestamp(t_f):%Y%m%d}.jsonl", "a", encoding="utf-8") as fh:
                                fh.write(json.dumps({"t_unix": t_f, "run": (self.ctx.gemeo or {}).get("run") if isinstance(self.ctx.gemeo, dict) else None,
                                                     "config": self.osc_config, "meta": self.forma["meta"],
                                                     "series": [{"canal": se["canal"], "nome": se["nome"],
                                                                 "t_us": [q["x"] for q in se["pontos"]], "v": [q["y"] for q in se["pontos"]]}
                                                                for se in series]}, default=lambda o: None) + "\n")
                        except OSError as e:
                            self.erro["osc_registro"] = str(e)
                if getattr(self, "osc_config", None):
                    self.leituras["osc"]["config"] = self.osc_config
            except Exception as e:                            # noqa: BLE001
                self.erro["osc"] = str(e)
            time.sleep(per)

    def _instrumentos(self):
        out = {}
        for nome in ("rd6018", "atorch", "owon", "osc"):
            ativo = nome in self.inst_obj
            d = dict(self.leituras.get(nome, {}))
            t = self.t_leitura.get(nome)
            d.update({"_ativo": ativo, "conectado": ativo and t is not None and agora() - t < 15,
                      "idade_s": (agora() - t) if t else None, "erro": self.erro.get(nome),
                      "emulado": type(self.inst_obj.get(nome)).__name__.startswith("Emu")})
            out[nome] = d
        return out

    def painel(self):
        with self.ctx.lock:
            st = self.ctx.gemeo; tg = self.ctx.t_gemeo
        inst = self._instrumentos()
        alarmes_b = self.inter.avaliar(self.ctx, inst)
        b = self.b; p = {"t_unix": agora(), "dut": self.dut}
        if st:
            p.update({"run": st.get("run"), "stage": st.get("stage"), "ligado": st.get("ligado"),
                      "gemeo_idade_s": agora() - tg, "med": st.get("med"), "diag": st.get("diag"),
                      "alarmes_gemeo": st.get("alarmes") or [],
                      "buck": ir.gemeo_buck(st, b.get("termico", {})), "perfil": self.cfg.get("perfil", "universal"), "conf": self.conf.atualizar(st, alarmes_b)})
        else:
            p.update({"run": None, "gemeo_idade_s": None, "buck": None, "conf": None, "alarmes_gemeo": []})
        at = inst.get("atorch", {})
        p["inst"] = inst
        p["carga"] = {"modo": at.get("modo") or b.get("atorch", {}).get("modo", "CR"),
                      "r_cr_ohm": (at.get("setpoint") if at.get("modo") == "CR" else None) or b.get("atorch", {}).get("r_cr_ohm"),
                      "r_config_ohm": b.get("atorch", {}).get("r_cr_ohm"), "lido_do_aparelho": bool(at.get("modo")),
                      "limites": b.get("atorch", {}).get("limites", {}),
                      "consistencia": ir.carga_consistente(at, b.get("atorch", {}).get("r_cr_ohm")),
                      "nota": (("modo e Rs lidos da Atorch pela USB; ajuste no próprio aparelho" if at.get("transporte") == "hid" else
                                "modo e setpoint ajustados no painel da Atorch (o protocolo BLE não lê CR)") if "atorch" in self.inst_obj else
                               "Atorch fora do Edge: modo CR e liga/desliga no próprio aparelho; os sinais vitais vêm da saída do conversor (J2) medida pela placa")}
        vit = ir.carga_vital(at, p.get("med"), p["carga"]["r_cr_ohm"])
        t = p["t_unix"]; dt = t - getattr(self, "_cg_t", t); self._cg_t = t
        if vit["p"] is not None and 0 < dt < 10:              # energia e tempo de carga integrados no Edge
            self._cg_wh = getattr(self, "_cg_wh", 0.0) + vit["p"] * dt / 3600
            if vit["i"] > 0.003: self._cg_tempo = getattr(self, "_cg_tempo", 0.0) + dt
        vit.update({"wh": getattr(self, "_cg_wh", None), "tempo_s": int(getattr(self, "_cg_tempo", 0))})
        p["carga"]["vital"] = vit
        rd = inst.get("rd6018", {})
        p["fonte"] = {"dv_set_out": (rd["v_out"] - rd["v_set"]) if _f(rd.get("v_out")) is not None and _f(rd.get("v_set")) is not None else None,
                      "limite_ensaio_a": self.cfg.get("alarmes", {}).get("iin_max_a"),
                      "uso_limite_pct": 100 * rd["i_out"] / rd["i_set"] if _f(rd.get("i_out")) is not None and _f(rd.get("i_set")) else None}
        p["comparacoes"] = ir.comparacoes(st, inst, b.get("comparacoes", {}))
        p["calib"] = {"derivacoes": (b.get("comparacoes", {}) or {}).get("derivacoes") or {}}   # aba Calibração do painel
        p["intertravamento"] = {"estado": self.inter.estado, "atuar": self.inter.atuar, "ultimo": self.inter.ultimo,
                                "alarmes": [{k: v for k, v in x.items() if k != "desliga"} for x in alarmes_b]}
        p["comandos_remotos"] = bool(b.get("comandos_remotos", {}).get("habilitado", False))
        p["programa"] = self.prog.status()
        p["hantek"] = {"ocupado": self.hant_ativo, "fase": self.hant_fase, "erro": self.hant_msg,
                       "habilitado": bool((b.get("comandos_remotos", {}).get("hantek", {}) or {}).get("habilitado", False))}
        crit = [x for x in alarmes_b + p["alarmes_gemeo"] if x.get("nivel") == "critico"]
        aten = [x for x in alarmes_b + p["alarmes_gemeo"] if x.get("nivel") == "atencao"]
        avisos = ir.avisos_preditivos(p.get("buck"), p.get("conf"), self.catalogo.get("preditivo") or {}) if p.get("ligado") else []
        p["manutencao"] = ir.plano_manutencao(alarmes_b + p["alarmes_gemeo"] + avisos, self.catalogo)
        p["geral"] = {"nivel": "critico" if crit else ("atencao" if aten else "ok"), "n_criticos": len(crit), "n_atencao": len(aten),
                      "estado_rdt": (p.get("conf") or {}).get("estado"), "intertravamento": self.inter.estado}
        return json.loads(json.dumps(p, default=lambda o: None).replace("NaN", "null").replace("Infinity", "null"))

    def executar(self):
        self.mqtt.connect()
        threading.Thread(target=self._ler_instrumentos, daemon=True).start()
        self.prog.retomar()                                   # retoma o programa de estresse se havia um ativo
        if "osc" in self.inst_obj:
            self._osc_thr = threading.Thread(target=self._ler_osc, daemon=True); self._osc_thr.start()
        dt = 1.0 / float(self.b.get("publicar_hz", 1.0))
        self.evento("borda", "início", f"instrumentos: {sorted(self.inst_obj)}; sem conexão: {sorted(self.erro)}")
        while True:
            t0 = agora()
            try:
                p = self.painel(); body = json.dumps(p)
                self.mqtt.publish(self.t_painel, body, qos=0); self.mqtt.publish(self.t_painel + "/estado", body, qos=1, retain=True)
                self._gravar(p); self._sessao("painel", body)
                if self.forma and self.forma["t_unix"] > self.t_forma_pub:
                    self.t_forma_pub = self.forma["t_unix"]; bf = json.dumps(self.forma)
                    self.mqtt.publish(self.t_forma, bf, qos=0, retain=True); self._sessao("forma", bf)
            except Exception as e:                            # noqa: BLE001
                print(f"[borda] erro no ciclo: {e}")
            time.sleep(max(0.0, dt - (agora() - t0)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=str(ROOT / "twin" / "config_gemeo.yaml"))
    ap.add_argument("--perfil", default=None, help="universal | modulo300 (padrão: o campo perfil do config)")
    ap.add_argument("--emular", default="", help="todos | lista separada por vírgula: rd6018,atorch,owon,osc")
    a = ap.parse_args()
    os.chdir(ROOT)
    cfg = ir.mg.aplicar_perfil(yaml.safe_load(Path(a.config).read_text(encoding="utf-8")), a.perfil)
    ServicoBorda(cfg, {x.strip() for x in a.emular.split(",") if x.strip()}).executar()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Cliente MQTT 3.1.1 mínimo (somente biblioteca padrão) usado pela plataforma do gêmeo RDT-Cond.

Suporta CONNECT (com TLS e certificado de cliente X.509 opcionais), SUBSCRIBE com
curingas, PUBLISH QoS 0/1 (com PUBACK), PINGREQ e reconexão automática com reinscrição.
Não depende de pacotes externos, para que a bancada rode apenas com Python + numpy/pandas/scipy/pyyaml.
"""
from __future__ import annotations
import select, socket, ssl, struct, threading, time
from typing import Callable

CONNECT, CONNACK, PUBLISH, PUBACK, SUBSCRIBE, SUBACK, PINGREQ, PINGRESP, DISCONNECT = 1, 2, 3, 4, 8, 9, 12, 13, 14


def _varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n % 128; n //= 128
        out.append(b | (0x80 if n else 0))
        if not n:
            return bytes(out)


def _str(s: str | bytes) -> bytes:
    b = s.encode("utf-8") if isinstance(s, str) else s
    return struct.pack("!H", len(b)) + b


def _packet(ptype: int, flags: int, body: bytes) -> bytes:
    return bytes([(ptype << 4) | flags]) + _varint(len(body)) + body


def read_packet(sock) -> tuple[int, int, bytes]:
    """Lê um pacote MQTT completo do socket: (tipo, flags, corpo)."""
    h = _recv_exact(sock, 1)[0]
    mult, n = 1, 0
    while True:
        b = _recv_exact(sock, 1)[0]
        n += (b & 0x7F) * mult; mult *= 128
        if not b & 0x80:
            break
    return h >> 4, h & 0x0F, _recv_exact(sock, n) if n else b""


def _recv_exact(sock, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("conexão encerrada")
        buf += chunk
    return bytes(buf)


def topic_matches(filtro: str, topico: str) -> bool:
    f, t = filtro.split("/"), topico.split("/")
    for i, p in enumerate(f):
        if p == "#":
            return True
        if i >= len(t) or (p != "+" and p != t[i]):
            return False
    return len(f) == len(t)


class MQTTClient:
    def __init__(self, client_id: str, host: str = "127.0.0.1", port: int = 1883, keepalive: int = 30,
                 tls: bool = False, ca: str | None = None, cert: str | None = None, key: str | None = None,
                 username: str | None = None, password: str | None = None):
        self.client_id, self.host, self.port, self.keepalive = client_id, host, port, keepalive
        self.tls, self.ca, self.cert, self.key = tls, ca, cert, key
        self.username, self.password = username, password
        self.on_message: Callable[[str, bytes], None] | None = None
        self.on_connect: Callable[[], None] | None = None
        self.subs: dict[str, int] = {}
        self.sock = None; self._lock = threading.Lock(); self._pid = 0
        self._stop = threading.Event(); self.connected = threading.Event()
        self._last_tx = 0.0; self.stats = {"rx": 0, "tx": 0, "reconexoes": 0}
        self.inflight: dict[int, bytes] = {}

    # ------------------------------------------------------------------ conexão
    def _open(self):
        s = socket.create_connection((self.host, self.port), timeout=10)
        if self.tls:
            ctx = ssl.create_default_context(cafile=self.ca) if self.ca else ssl.create_default_context()
            ctx.minimum_version = ssl.TLSVersion.TLSv1_2
            if self.cert:
                ctx.load_cert_chain(self.cert, self.key)
            s = ctx.wrap_socket(s, server_hostname=self.host)
        flags = 0x02  # clean session
        payload = _str(self.client_id)
        if self.username:
            flags |= 0x80; payload += _str(self.username)
            if self.password:
                flags |= 0x40; payload += _str(self.password)
        body = _str("MQTT") + bytes([4, flags]) + struct.pack("!H", self.keepalive) + payload
        s.sendall(_packet(CONNECT, 0, body))
        t, _, b = read_packet(s)
        if t != CONNACK or b[1] != 0:
            raise ConnectionError(f"CONNACK recusado (código {b[1] if len(b) > 1 else '?'})")
        s.settimeout(30.0)       # leitura só após select: um pacote nunca é lido pela metade
        self.sock = s; self._last_tx = time.monotonic()
        for topic, qos in self.subs.items():
            self._send_subscribe(topic, qos)
        for pkt in list(self.inflight.values()):          # QoS 1 sem PUBACK: reenvia com DUP
            self._send(bytes([pkt[0] | 0x08]) + pkt[1:])
        self.connected.set()
        if self.on_connect:
            self.on_connect()

    def connect(self, timeout: float = 15.0):
        threading.Thread(target=self._loop, daemon=True, name=f"mqtt-{self.client_id}").start()
        if not self.connected.wait(timeout):
            raise ConnectionError(f"sem conexão com o broker {self.host}:{self.port}")
        return self

    def _loop(self):
        backoff = 1.0
        while not self._stop.is_set():
            try:
                if self.sock is None:
                    self._open(); backoff = 1.0
                s = self.sock
                pronto = (isinstance(s, ssl.SSLSocket) and s.pending() > 0) or select.select([s], [], [], 1.0)[0]
                if not pronto:
                    self._maybe_ping(); continue
                t, fl, b = read_packet(s)
                self._handle(t, fl, b); self._maybe_ping()
            except Exception:
                self.connected.clear()
                if self._stop.is_set():
                    break
                if self.sock is not None:
                    try: self.sock.close()
                    except Exception: pass
                    self.sock = None; self.stats["reconexoes"] += 1
                if self._stop.wait(backoff):
                    break
                backoff = min(backoff * 2, 30.0)

    def _maybe_ping(self):
        if time.monotonic() - self._last_tx > self.keepalive / 2:
            self._send(_packet(PINGREQ, 0, b""))

    def _handle(self, t, fl, b):
        if t == PUBACK:
            self.inflight.pop(struct.unpack("!H", b[:2])[0], None)
        elif t == PUBLISH:
            qos = (fl >> 1) & 3
            n = struct.unpack("!H", b[:2])[0]; topic = b[2:2 + n].decode("utf-8"); i = 2 + n
            if qos:
                pid = b[i:i + 2]; i += 2
                self._send(_packet(PUBACK, 0, pid))
            self.stats["rx"] += 1
            if self.on_message:
                try:
                    self.on_message(topic, b[i:])
                except Exception as e:  # erro do consumidor não derruba a conexão
                    print(f"[mqtt] erro no tratamento de {topic}: {e}")

    # ------------------------------------------------------------------ envio
    def _send(self, data: bytes):
        with self._lock:
            if self.sock is None:
                raise ConnectionError("desconectado")
            self.sock.sendall(data); self._last_tx = time.monotonic()

    def _next_pid(self) -> int:
        self._pid = self._pid % 65535 + 1
        return self._pid

    def _send_subscribe(self, topic, qos):
        body = struct.pack("!H", self._next_pid()) + _str(topic) + bytes([qos])
        self._send(_packet(SUBSCRIBE, 0x02, body))

    def subscribe(self, topic: str, qos: int = 1):
        self.subs[topic] = qos
        if self.sock is not None:
            self._send_subscribe(topic, qos)

    def publish(self, topic: str, payload: bytes | str, qos: int = 0, retain: bool = False) -> bool:
        if isinstance(payload, str):
            payload = payload.encode("utf-8")
        pid = self._next_pid() if qos else None
        pkt = _packet(PUBLISH, (qos << 1) | int(retain), _str(topic) + (struct.pack("!H", pid) if qos else b"") + payload)
        if qos:
            if len(self.inflight) > 10000:                    # limite de memória sem broker
                self.inflight.pop(next(iter(self.inflight)))
            self.inflight[pid] = pkt                          # reenviado na reconexão até o PUBACK
        try:
            self._send(pkt); self.stats["tx"] += 1
            return True
        except Exception:
            return False

    def disconnect(self, espera_s: float = 5.0):
        t = time.monotonic()                                  # aguarda os PUBACK pendentes antes de sair
        while self.inflight and time.monotonic() - t < espera_s and self.connected.is_set():
            time.sleep(0.05)
        self._stop.set()
        try:
            self._send(_packet(DISCONNECT, 0, b""))
        except Exception:
            pass
        if self.sock is not None:
            try: self.sock.close()
            except Exception: pass

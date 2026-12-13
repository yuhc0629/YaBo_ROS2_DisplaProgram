#!/usr/bin/env python3
"""Zero-dependency pure-Python HTTP + RFC6455 WebSocket server for RDK X5."""

import asyncio
import base64
import hashlib
import json
import mimetypes
import struct
import threading
from pathlib import Path

WS_GUID = '258EAFA5-E914-47DA-95CA-C5AB0DC85B11'


def _encode_ws_text(text: str) -> bytes:
    payload = text.encode('utf-8')
    length = len(payload)
    header = bytearray([0x81])
    if length < 126:
        header.append(length)
    elif length < 65536:
        header.append(126)
        header += struct.pack('!H', length)
    else:
        header.append(127)
        header += struct.pack('!Q', length)
    return bytes(header) + payload


async def _read_ws_frame(reader: asyncio.StreamReader):
    head = await reader.readexactly(2)
    opcode = head[0] & 0x0F
    masked = (head[1] & 0x80) != 0
    length = head[1] & 0x7F
    if length == 126:
        length = struct.unpack('!H', await reader.readexactly(2))[0]
    elif length == 127:
        length = struct.unpack('!Q', await reader.readexactly(8))[0]
    mask_key = await reader.readexactly(4) if masked else b''
    data = await reader.readexactly(length)
    if masked:
        data = bytes(b ^ mask_key[i % 4] for i, b in enumerate(data))
    return opcode, data


class WorkbenchWebServer:
    def __init__(self, web_dir: str, host: str = '0.0.0.0', port: int = 8088, on_message=None):
        self.web_dir = Path(web_dir).resolve()
        self.host = host
        self.port = port
        self.on_message = on_message
        self._clients = set()
        self._loop = None
        self._thread = None
        self._server = None
        self._ready = threading.Event()

    def start(self):
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        self._ready.wait(timeout=5.0)

    def stop(self):
        if self._loop and self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)

    def broadcast(self, payload: dict):
        if not self._loop or not self._clients:
            return
        frame = _encode_ws_text(json.dumps(payload, separators=(',', ':')))
        self._loop.call_soon_threadsafe(self._broadcast_in_loop, frame)

    def _broadcast_in_loop(self, frame: bytes):
        dead = []
        for writer in list(self._clients):
            try:
                writer.write(frame)
            except Exception:
                dead.append(writer)
        for writer in dead:
            self._clients.discard(writer)
            try:
                writer.close()
            except Exception:
                pass

    def _run_loop(self):
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._server = self._loop.run_until_complete(
                asyncio.start_server(self._handle_conn, self.host, self.port)
            )
            self._ready.set()
            self._loop.run_forever()
        finally:
            if self._server:
                self._server.close()
            self._loop.close()

    async def _handle_conn(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        try:
            raw_head = await asyncio.wait_for(reader.readuntil(b'\r\n\r\n'), timeout=5.0)
        except Exception:
            writer.close()
            return

        lines = raw_head.decode('utf-8', errors='ignore').split('\r\n')
        if not lines or len(lines[0].split()) < 2:
            writer.close()
            return

        method, path = lines[0].split()[:2]
        headers = {}
        for line in lines[1:]:
            if ':' in line:
                k, v = line.split(':', 1)
                headers[k.strip().lower()] = v.strip()

        if headers.get('upgrade', '').lower() == 'websocket' and path.startswith('/ws'):
            await self._handle_ws(reader, writer, headers)
        else:
            await self._handle_http(writer, method, path)

    async def _handle_http(self, writer: asyncio.StreamWriter, method: str, path: str):
        clean_path = path.split('?', 1)[0]
        if clean_path in ('/', ''):
            clean_path = '/index.html'
        target = (self.web_dir / clean_path.lstrip('/')).resolve()

        if not str(target).startswith(str(self.web_dir)) or not target.is_file():
            body = b'404 Not Found'
            resp = (
                b'HTTP/1.1 404 Not Found\r\nContent-Type: text/plain\r\n'
                + f'Content-Length: {len(body)}\r\nConnection: close\r\n\r\n'.encode()
                + body
            )
            writer.write(resp)
            await writer.drain()
            writer.close()
            return

        ctype, _ = mimetypes.guess_type(str(target))
        ctype = ctype or 'application/octet-stream'
        data = target.read_bytes()
        resp = (
            b'HTTP/1.1 200 OK\r\n'
            + f'Content-Type: {ctype}; charset=utf-8\r\n'.encode()
            + f'Content-Length: {len(data)}\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n'.encode()
            + (b'' if method == 'HEAD' else data)
        )
        writer.write(resp)
        await writer.drain()
        writer.close()

    async def _handle_ws(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, headers: dict):
        key = headers.get('sec-websocket-key', '')
        accept = base64.b64encode(hashlib.sha1((key + WS_GUID).encode()).digest()).decode()
        handshake = (
            'HTTP/1.1 101 Switching Protocols\r\n'
            'Upgrade: websocket\r\n'
            'Connection: Upgrade\r\n'
            f'Sec-WebSocket-Accept: {accept}\r\n\r\n'
        ).encode()
        writer.write(handshake)
        await writer.drain()

        self._clients.add(writer)
        try:
            while True:
                opcode, data = await _read_ws_frame(reader)
                if opcode == 0x8:
                    break
                if opcode == 0x9:
                    writer.write(bytes([0x8A, len(data)]) + data)
                    await writer.drain()
                elif opcode == 0x1 and self.on_message:
                    try:
                        self.on_message(json.loads(data.decode('utf-8')))
                    except Exception:
                        pass
        except Exception:
            pass
        finally:
            self._clients.discard(writer)
            try:
                writer.close()
            except Exception:
                pass

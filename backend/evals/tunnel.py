"""SSH 本地端口转发器：把远端 Ollama（127.0.0.1:11434）映射到本机回环端口。

评测跑批（T5）用：远端模型服务器上的 Ollama 只监听服务器自身回环地址，
本机经 paramiko Transport 开 `direct-tcpip` channel 逐连接转发。转发器在
整个跑批期间需稳定存活（daemon 线程 socketserver），用完 Ctrl-C / kill 掉。

用法（backend/ 目录）：

    # 先设连接参数（无敏感默认值，缺省为占位符，不指向任何真实服务器）：
    export TUNNEL_HOST=<服务器地址> TUNNEL_PORT=<SSH端口> \
           TUNNEL_USER=<用户名> TUNNEL_PASSWORD=<密码>
    .venv/bin/python -m evals.tunnel                # 默认本机 127.0.0.1:11434
    .venv/bin/python -m evals.tunnel --port 211434  # 本机端口被占时换端口
    .venv/bin/python -m evals.tunnel --check        # 只探测连通性（/api/version）后退出

连接参数读环境变量 TUNNEL_HOST / TUNNEL_PORT / TUNNEL_USER / TUNNEL_PASSWORD
（默认值为占位符，真实租用服务器坐标不进仓库），也可用命令行参数覆盖；
密码无默认值，必须经环境变量或 --password 给出。
依赖：paramiko（仅评测机安装，非产品依赖）。
"""

from __future__ import annotations

import argparse
import json
import socket
import threading
import urllib.request
from pathlib import Path

import paramiko
from paramiko.channel import Channel

#: SSH 连接默认值一律为占位符（真实服务器坐标经 TUNNEL_HOST/TUNNEL_PORT/TUNNEL_USER 传入）。
DEFAULT_HOST = "127.0.0.1"
DEFAULT_SSH_PORT = 22222
DEFAULT_USER = "example"
#: 远端 Ollama 监听地址（服务器自身回环，不对外）。
REMOTE_HOST = "127.0.0.1"
REMOTE_PORT = 11434
#: 本机默认监听端口（被占时用 --port 换 211434）。
DEFAULT_LOCAL_PORT = 11434

_SOCK_BUF = 65536


def _drain(src: socket.socket | Channel, dst: socket.socket | Channel) -> None:
    """单向搬运直至对端关闭；任一侧异常时双向关闭，异常吞掉（连接级隔离）。"""
    try:
        while True:
            data = src.recv(_SOCK_BUF)
            if not data:
                break
            dst.sendall(data)
    except OSError:
        pass
    finally:
        for end in (src, dst):
            try:
                end.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        try:
            src.close()
        except OSError:
            pass
        try:
            dst.close()
        except OSError:
            pass


def _pump(client_sock: socket.socket, transport: paramiko.Transport) -> None:
    """一条本地 TCP 连接 = 一个 direct-tcpip channel，双向搬运。"""
    try:
        channel = transport.open_channel(
            "direct-tcpip", (REMOTE_HOST, REMOTE_PORT), client_sock.getpeername()
        )
    except paramiko.SSHException:
        client_sock.close()
        return
    threading.Thread(
        target=_drain, args=(client_sock, channel), daemon=True
    ).start()
    _drain(channel, client_sock)


def serve(
    *,
    host: str,
    ssh_port: int,
    user: str,
    password: str,
    local_port: int,
) -> None:
    """连接 SSH 并在本机 local_port 上持续服务，直至进程被杀或 SSH 断开。"""
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(
        host,
        port=ssh_port,
        username=user,
        password=password,
        look_for_keys=False,
        allow_agent=False,
    )
    transport = ssh.get_transport()
    assert transport is not None
    transport.set_keepalive(15)

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", local_port))
    server.listen(16)
    print(f"隧道就绪：127.0.0.1:{local_port} → {host}:{ssh_port} → {REMOTE_HOST}:{REMOTE_PORT}", flush=True)

    def _probe_and_print() -> None:
        try:
            print("探活：", probe(local_port), flush=True)
        except Exception as exc:  # noqa: BLE001 —— 探活失败不杀隧道，主循环继续服务
            print("探活失败（隧道仍在服务，可用 --check 复查）：", exc, flush=True)

    threading.Thread(target=_probe_and_print, daemon=True).start()
    try:
        while True:
            client_sock, _peer = server.accept()
            threading.Thread(
                target=_pump, args=(client_sock, transport), daemon=True
            ).start()
    except KeyboardInterrupt:
        print("收到 Ctrl-C，关闭隧道")
    finally:
        server.close()
        ssh.close()


def probe(local_port: int, timeout_s: float = 30.0) -> dict:
    """经隧道 GET /api/version，返回 Ollama 版本信息 dict（探测连通性与版本）。"""
    with urllib.request.urlopen(
        f"http://127.0.0.1:{local_port}/api/version", timeout=timeout_s
    ) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main(argv: list[str] | None = None) -> None:
    import os

    parser = argparse.ArgumentParser(
        prog="evals.tunnel",
        description="SSH 本地转发器：本机回环端口 → 远端服务器回环上的 Ollama",
    )
    parser.add_argument("--host", default=os.environ.get("TUNNEL_HOST", DEFAULT_HOST))
    parser.add_argument(
        "--ssh-port", type=int, default=int(os.environ.get("TUNNEL_PORT", DEFAULT_SSH_PORT))
    )
    parser.add_argument("--user", default=os.environ.get("TUNNEL_USER", DEFAULT_USER))
    parser.add_argument(
        "--password", default=os.environ.get("TUNNEL_PASSWORD"),
        help="SSH 密码（默认读 TUNNEL_PASSWORD 环境变量）",
    )
    parser.add_argument(
        "--port", type=int, default=DEFAULT_LOCAL_PORT,
        help=f"本机监听端口（默认 {DEFAULT_LOCAL_PORT}，被占时换 211434）",
    )
    parser.add_argument(
        "--check", action="store_true",
        help="不起服务：对已存在的本机端口探活一次（排查既有隧道）",
    )
    args = parser.parse_args(argv)

    if args.check:
        print(json.dumps(probe(args.port), ensure_ascii=False))
        return
    if not args.password:
        parser.error("缺 SSH 密码：设 TUNNEL_PASSWORD 环境变量或用 --password")
    serve(
        host=args.host,
        ssh_port=args.ssh_port,
        user=args.user,
        password=args.password,
        local_port=args.port,
    )


if __name__ == "__main__":
    main()

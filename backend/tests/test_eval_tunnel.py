"""evals.tunnel 连接参数测试：默认值必须是占位符，真实坐标只经环境变量/命令行传入。

被测缝：evals.tunnel.main 的参数装配（host/ssh-port/user 的默认值与环境变量覆盖）。
不起 SSH 连接、不监听端口（serve 被 mock）。
"""

from __future__ import annotations

import pytest

pytest.importorskip("paramiko")  # tunnel 依赖仅在评测机安装（非产品依赖），缺失时跳过


def test_connection_defaults_are_placeholders_not_real_server():
    """默认 host/端口/用户名不得含真实租用服务器信息（占位符 127.0.0.1/22222/example）。"""
    from evals import tunnel

    assert tunnel.DEFAULT_HOST == "127.0.0.1"
    assert tunnel.DEFAULT_SSH_PORT == 22222
    assert tunnel.DEFAULT_USER == "example"


def test_main_uses_placeholder_defaults_when_env_unset(monkeypatch):
    from evals import tunnel

    calls: dict = {}
    monkeypatch.setattr(tunnel, "serve", lambda **kwargs: calls.update(kwargs))
    for name in ("TUNNEL_HOST", "TUNNEL_PORT", "TUNNEL_USER"):
        monkeypatch.delenv(name, raising=False)

    tunnel.main(["--password", "secret"])

    assert calls == {
        "host": "127.0.0.1", "ssh_port": 22222, "user": "example",
        "password": "secret", "local_port": 11434,
    }


def test_main_env_vars_override_placeholders(monkeypatch):
    from evals import tunnel

    calls: dict = {}
    monkeypatch.setattr(tunnel, "serve", lambda **kwargs: calls.update(kwargs))
    monkeypatch.setenv("TUNNEL_HOST", "gpu1.example.internal")
    monkeypatch.setenv("TUNNEL_PORT", "22022")
    monkeypatch.setenv("TUNNEL_USER", "eval")

    tunnel.main(["--password", "secret", "--port", "211434"])

    assert calls == {
        "host": "gpu1.example.internal", "ssh_port": 22022, "user": "eval",
        "password": "secret", "local_port": 211434,
    }

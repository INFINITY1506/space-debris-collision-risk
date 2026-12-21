from types import SimpleNamespace

import backend.main as main


def _request(peer="203.0.113.9", forwarded=None):
    headers = {} if forwarded is None else {"x-forwarded-for": forwarded}
    return SimpleNamespace(client=SimpleNamespace(host=peer), headers=headers)


def test_frontend_serves_files_inside_dist(tmp_path):
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "assets" / "app.js").write_text("ok")

    assert main._resolve_frontend_file(dist, "assets/app.js") == (dist / "assets" / "app.js").resolve()


def test_frontend_refuses_paths_outside_dist(tmp_path):
    dist = tmp_path / "dist"
    dist.mkdir()
    (tmp_path / "secret.txt").write_text("secret")

    assert main._resolve_frontend_file(dist, "../secret.txt") is None
    assert main._resolve_frontend_file(dist, "assets/../../secret.txt") is None
    assert main._resolve_frontend_file(dist, str(tmp_path / "secret.txt")) is None
    assert main._resolve_frontend_file(dist, "/etc/passwd") is None


def test_frontend_refuses_symlink_escaping_dist(tmp_path):
    dist = tmp_path / "dist"
    dist.mkdir()
    (tmp_path / "secret.txt").write_text("secret")
    (dist / "link.txt").symlink_to(tmp_path / "secret.txt")

    assert main._resolve_frontend_file(dist, "link.txt") is None


def test_client_ip_ignores_forwarded_headers_without_trusted_proxy(monkeypatch):
    monkeypatch.setattr(main, "TRUSTED_PROXY_HOPS", 0)

    assert main._client_ip(_request(forwarded="1.1.1.1")) == "203.0.113.9"


def test_client_ip_uses_address_appended_by_trusted_proxy(monkeypatch):
    monkeypatch.setattr(main, "TRUSTED_PROXY_HOPS", 1)

    # A client cannot pick its rate-limit bucket by sending its own header:
    # the proxy appends the real address on the right.
    assert main._client_ip(_request(forwarded="1.1.1.1, 198.51.100.7")) == "198.51.100.7"
    assert main._client_ip(_request(forwarded="198.51.100.7")) == "198.51.100.7"
    assert main._client_ip(_request(forwarded=None)) == "203.0.113.9"

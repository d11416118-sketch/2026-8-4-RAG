from __future__ import annotations

from unittest.mock import Mock

import pytest
import requests

from loaders.web_loader import WebLoader


class FakeResponse:
    def __init__(self, html: str, content_type: str = "text/html; charset=utf-8") -> None:
        self._content = html.encode("utf-8")
        self.headers = {
            "content-type": content_type,
            "content-length": str(len(self._content)),
        }
        self.encoding = "utf-8"
        self.apparent_encoding = "utf-8"

    def raise_for_status(self) -> None:
        return None

    def iter_content(self, chunk_size: int):
        yield self._content


def test_web_extracts_main_and_removes_unwanted_tags() -> None:
    html = """
    <html><head><title>產品官網</title><style>hidden-style</style></head>
    <body><nav>hidden-nav</nav><main><h1>保存方式</h1>
    <p>冷藏可保存三天。</p><script>hidden-script</script>
    <table><tr><th>型號</th><th>天數</th></tr><tr><td>A</td><td>3</td></tr></table>
    </main><footer>hidden-footer</footer></body></html>
    """
    session = Mock()
    session.get.return_value = FakeResponse(html)

    units = WebLoader("https://example.com/product", session=session).load()

    assert len(units) == 1
    assert units[0].source_type == "web"
    assert units[0].locator_type == "url"
    assert units[0].title == "保存方式"
    assert "冷藏可保存三天" in units[0].text
    assert "型號: A" in units[0].text
    assert "hidden" not in units[0].text
    kwargs = session.get.call_args.kwargs
    assert kwargs["stream"] is True
    assert isinstance(kwargs["timeout"], tuple)


def test_web_timeout_is_propagated() -> None:
    session = Mock()
    session.get.side_effect = requests.Timeout("timeout")
    with pytest.raises(requests.Timeout):
        WebLoader("https://example.com/product", session=session).load()


def test_web_rejects_non_html() -> None:
    session = Mock()
    session.get.return_value = FakeResponse("plain text", "text/plain")
    with pytest.raises(ValueError, match="content-type"):
        WebLoader("https://example.com/file", session=session).load()


def test_web_warns_when_static_html_has_no_content() -> None:
    session = Mock()
    session.get.return_value = FakeResponse("<html><body><div id='app'></div></body></html>")
    with pytest.warns(UserWarning, match="JavaScript"):
        units = WebLoader("https://example.com/app", session=session).load()
    assert units == []

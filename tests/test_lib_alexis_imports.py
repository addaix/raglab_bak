"""``raglab_bak.retrieval.lib_alexis``: its imports are declared, it imports without an OpenAI key, and the clients are built on first use.

The heavy third-party packages are replaced by stubs for the import (the real ones only
matter in a deployment); ``langchain_openai`` is always a recording stub, so no test builds
a real client or calls the API.
"""

import ast
import importlib
import re
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
MODULE = "raglab_bak.retrieval.lib_alexis"
#: import name -> the distribution that provides it, where the two differ.
DISTRIBUTION = {
    "docx": "python-docx",
    "dotenv": "python-dotenv",
    "sklearn": "scikit-learn",
    "langchain_openai": "langchain-openai",
}


class _Recorder:
    """A stand-in for a package: any attribute is a callable stub."""

    def __init__(self, name):
        self.name = name

    def __getattr__(self, attr):
        if attr.startswith("__"):
            raise AttributeError(attr)
        return lambda *a, **k: None


def _stub(name, **attrs):
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    module.__getattr__ = lambda attr: (
        (lambda *a, **k: None) if not attr.startswith("__") else (_ for _ in ()).throw(AttributeError(attr))
    )
    return module


class FakeOpenAI:
    made: list = []

    def __init__(self, **kwargs):
        type(self).made.append(kwargs)


class FakeChatOpenAI(FakeOpenAI):
    """Like langchain-core 1.0: ``invoke`` returns a message with ``.content``; there is no ``predict``."""

    def invoke(self, prompt):
        return types.SimpleNamespace(content=f"answer to: {prompt}")


class FakeEmbeddings(FakeOpenAI):
    def embed_query(self, text):
        return [1.0, 0.0]

    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]


@pytest.fixture
def lib(monkeypatch):
    """lib_alexis imported fresh with no OPENAI_API_KEY, the heavy packages stubbed, and the recording OpenAI classes."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    FakeOpenAI.made = []
    langchain = _stub("langchain_openai", ChatOpenAI=FakeChatOpenAI, OpenAIEmbeddings=FakeEmbeddings)
    monkeypatch.setitem(sys.modules, "langchain_openai", langchain)
    for name in _third_party_imports() - {"langchain_openai"}:
        try:
            importlib.import_module(name)
        except Exception:  # noqa: BLE001 - not installed (or broken) here: stand in for it
            parts = name.split(".")
            for i in range(1, len(parts) + 1):
                monkeypatch.setitem(sys.modules, ".".join(parts[:i]), _stub(".".join(parts[:i])))
    monkeypatch.delitem(sys.modules, MODULE, raising=False)
    module = importlib.import_module(MODULE)
    module.get_chat.cache_clear()
    module.get_embeddings_model.cache_clear()
    yield module
    sys.modules.pop(MODULE, None)


def _imports_of(path: Path) -> set[str]:
    found = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            found |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.add(node.module)
    return found


def _third_party_imports() -> set[str]:
    names = _imports_of(ROOT / "raglab_bak" / "retrieval" / "lib_alexis.py")
    return {
        n for n in names if n.split(".")[0] not in sys.stdlib_module_names and not n.startswith("raglab_bak")
    }


def _declared() -> set[str]:
    try:
        import tomllib
    except ImportError:  # Python 3.10
        pytest.skip("tomllib needs Python 3.11")
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    requirements = meta["dependencies"] + meta["optional-dependencies"]["lib_alexis"]
    return {re.split(r"[<>=!~\[; ]", r, maxsplit=1)[0].lower().replace("_", "-") for r in requirements}


def test_every_import_of_lib_alexis_is_declared():
    declared = _declared()
    missing = {
        n
        for n in _third_party_imports()
        if DISTRIBUTION.get(n.split(".")[0], n.split(".")[0]).lower().replace("_", "-") not in declared
    }
    assert not missing, f"lib_alexis imports {sorted(missing)} but pyproject.toml does not declare them"


def test_it_imports_without_an_openai_key_and_builds_no_client(lib):
    assert FakeOpenAI.made == []


def test_the_clients_are_built_on_first_use_and_once(lib, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "example-key")
    assert lib.get_embeddings_model() is lib.get_embeddings_model()
    assert lib.embeddings_model is lib.get_embeddings_model()  # the old module attribute still works
    assert [k["api_key"] for k in FakeOpenAI.made] == ["example-key"]
    assert lib.chat("hello") == "answer to: hello"  # invoke(...).content, not the removed predict
    assert lib.get_chat() is lib.chat
    assert len(FakeOpenAI.made) == 2


def test_the_functions_use_the_lazy_clients(lib):
    vector = lib.query_embedding("anything")
    assert list(vector) == [1.0, 0.0]
    answer = lib.query_answer("q?", {"d": "text of the document"}, [("d", 0, 4)])
    assert answer == "answer to: Answer question q? using the following documents: text"


def test_an_unknown_module_attribute_is_still_an_attribute_error(lib):
    with pytest.raises(AttributeError):
        lib.nonexistent

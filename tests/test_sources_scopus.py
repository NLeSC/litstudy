import sys
import types
from types import SimpleNamespace
import pytest

from litstudy.sources import scopus


def _make_dummy_record(title="Sample Paper", doi="10.1000/test", eid="2-s2.0-123"):
    return SimpleNamespace(
        title=title,
        doi=doi,
        pubmed_id=None,
        eid=eid,
    )


def test_from_identifier_pybliometrics_v4_success(tmp_path, monkeypatch):
    from pybliometrics.exception import Scopus404Error  # noqa: F401
    import pybliometrics.scopus as pyb_scopus

    calls = []

    def fake_abstract_retrieval(identifier, id_type=None, view="FULL"):
        calls.append((identifier, id_type, view))
        return _make_dummy_record()

    monkeypatch.setattr(scopus, "SCOPUS_CACHE", str(tmp_path / "scopus_cache"))
    monkeypatch.setattr(pyb_scopus, "AbstractRetrieval", fake_abstract_retrieval)

    doc = scopus.ScopusDocument.from_doi("10.1000/test")
    assert isinstance(doc, scopus.ScopusDocument)
    assert doc.title == "Sample Paper"
    assert doc.id.doi == "10.1000/test"
    assert doc.doc.eid == "2-s2.0-123"
    assert calls == [("10.1000/test", "doi", "FULL")]


def test_from_identifier_pybliometrics_v4_404_cached(tmp_path, monkeypatch):
    from pybliometrics.exception import Scopus404Error
    import pybliometrics.scopus as pyb_scopus

    calls = []

    def fake_abstract_retrieval(identifier, id_type=None, view="FULL"):
        calls.append((identifier, id_type, view))
        raise Scopus404Error("not found")

    monkeypatch.setattr(scopus, "SCOPUS_CACHE", str(tmp_path / "scopus_cache"))
    monkeypatch.setattr(pyb_scopus, "AbstractRetrieval", fake_abstract_retrieval)

    with pytest.raises(Scopus404Error):
        scopus.ScopusDocument.from_eid("2-s2.0-missing")

    # Second call should raise from cache without invoking AbstractRetrieval again
    with pytest.raises(Scopus404Error):
        scopus.ScopusDocument.from_eid("2-s2.0-missing")

    assert calls == [("2-s2.0-missing", "eid", "FULL")]


def test_from_identifier_pybliometrics_v3_fallback(tmp_path, monkeypatch):
    class LegacyScopus404Error(Exception):
        pass

    calls = []

    def fake_abstract_retrieval(identifier, id_type=None, view="FULL"):
        calls.append((identifier, id_type, view))
        raise LegacyScopus404Error("legacy 404")

    fake_legacy_exc_mod = types.ModuleType("pybliometrics.scopus.exception")
    fake_legacy_exc_mod.Scopus404Error = LegacyScopus404Error

    fake_scopus_mod = types.ModuleType("pybliometrics.scopus")
    fake_scopus_mod.AbstractRetrieval = fake_abstract_retrieval
    fake_scopus_mod.exception = fake_legacy_exc_mod

    monkeypatch.setattr(scopus, "SCOPUS_CACHE", str(tmp_path / "scopus_cache_v3"))
    monkeypatch.setitem(sys.modules, "pybliometrics.exception", None)
    monkeypatch.setitem(sys.modules, "pybliometrics.scopus", fake_scopus_mod)
    monkeypatch.setitem(sys.modules, "pybliometrics.scopus.exception", fake_legacy_exc_mod)

    with pytest.raises(LegacyScopus404Error):
        scopus.ScopusDocument.from_doi("10.1000/legacy-missing")

    with pytest.raises(LegacyScopus404Error):
        scopus.ScopusDocument.from_doi("10.1000/legacy-missing")

    assert calls == [("10.1000/legacy-missing", "doi", "FULL")]

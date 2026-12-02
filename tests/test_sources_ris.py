from litstudy.sources.ris import load_ris_file, export_ris_file
import os
import tempfile


def test_load_ris_file():
    path = os.path.dirname(__file__) + "/resources/example.ris"
    docs = load_ris_file(path)

    assert len(docs) == 25

    doc = docs[0]

    assert doc.title == "The European Approach to the Exascale Challenge"
    assert doc.publication_year == 2019
    assert len(doc.keywords) == 6
    assert "Ecosystems" in doc.keywords
    assert len(doc.abstract) == 990
    assert len(doc.authors) == 2

    author = doc.authors[0]
    assert author.name == "G. Kalbe"


def test_export_ris_file():
    path = os.path.dirname(__file__) + "/resources/example.ris"
    docs = load_ris_file(path)

    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = os.path.join(tmpdir, "exported.ris")
        export_ris_file(out_path, docs)
        reloaded = load_ris_file(out_path)
        assert len(reloaded) == len(docs)
        assert reloaded[0].title == docs[0].title
        assert reloaded[0].publication_year == docs[0].publication_year

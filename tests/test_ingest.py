"""T03 ingestion tests: toy files of each format, CPU only. Uses the word-based token estimate (no model download)."""
import json
import logging
import random
from pathlib import Path

import pytest
import yaml

from nlpinv.ingest import build as build_mod
from nlpinv.ingest.chunking import approx_count, chunk_paragraphs, chunk_rows, get_counter
from nlpinv.ingest.clean import clean_text, strip_repeated_lines
from nlpinv.ingest.dates import doc_date, extract_period, extract_years
from nlpinv.ingest.parsers import parse
from nlpinv.ingest.pipeline import make_chunks
from nlpinv.ingest.store import Store

SIZE, OVERLAP, RESERVE = 64, 8, 2


def make_pdf(path, pages):
    """Minimal valid multi-page PDF (Helvetica, one text line per entry)."""
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", None, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for lines in pages:
        n = len(objs) + 1
        stream = "BT /F1 11 Tf 40 760 Td 14 TL " + " ".join(f"({ln}) Tj T*" for ln in lines) + " ET"
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {n + 1} 0 R "
                    f"/Resources << /Font << /F1 3 0 R >> >> >>")
        objs.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
        kids.append(f"{n} 0 R")
    objs[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"
    out, offs = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offs.append(len(out))
        out += f"{i} 0 obj\n{o}\nendobj\n".encode()
    x = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offs)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{x}\n%%EOF".encode()
    path.write_bytes(out)


HTML = """<html><head><title>Offshore Wind Report 2023</title><script>var x=1;</script></head><body>
<nav>Home | About | Contact</nav><div class="cookie-banner">We use cookies</div>
<main><h1>Offshore wind</h1><p>Vineyard Wind 1 has a capacity of 806 MW in 2023.</p>
<h2>Costs</h2><p>Costs fell in Q2 2023 to 90 USD/MWh.</p><ul><li>Item <b>one</b></li></ul>
<table><tr><th>Project</th><th>MW</th></tr><tr><td>South Fork</td><td>132</td></tr></table></main>
<footer>Copyright footer text</footer></body></html>"""


@pytest.fixture
def raw(tmp_path):
    d = tmp_path / "raw"
    d.mkdir()
    make_pdf(d / "A_report.pdf", [["Wind capacity grew in 2022.", "Offshore additions reached 3.8 GW in 2023."]] * 2)
    (d / "B_page.html").write_text(HTML, encoding="utf-8")
    rows = ["Area,Year,Source,Generation (TWh)"] + \
           [f"{a},{y},Wind,{random.Random(i).random():.2f}" for i, (a, y) in
            enumerate((a, y) for a in ("Germany", "France") for y in range(2015, 2025))]
    (d / "C_gen.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (d / "D_notes.txt").write_text("First line title\n\nSecond paragraph about grid constraints in 2021.\n", encoding="utf-8")
    (d / "E_data.json").write_text(json.dumps([{"project": "X", "year": 2020, "mw": 10},
                                               {"project": "Y", "year": 2021, "mw": 20}]), encoding="utf-8")
    return d


def cfg(tmp_path, raw):
    return {"paths": {"raw": str(raw), "index": str(tmp_path / "index"), "sources": str(tmp_path / "none.csv")},
            "chunking": {"size_tokens": SIZE, "overlap_tokens": OVERLAP},
            "models": {"embedding": "definitely/not-a-real-model"}}  # forces the offline fallback


# ---------- units ----------
def test_clean_text_joins_hyphenation_and_keeps_paragraphs():
    out = clean_text("renew-\nable  energy\x00 grew.\nSecond line.\n\n\nNew   para.")
    assert out == "renewable energy grew. Second line.\n\nNew para."


def test_clean_text_maps_symbol_font_dash_to_hyphen():
    # U+F02D (private-use Symbol-font dash) is a list bullet in P14; it must become "-" and never trigger a hyphen rejoin
    out = clean_text("The purpose is to: \uf02d determine if the estimate\nneeds updating \uf02d\nconfirm costs")
    assert "\uf02d" not in out
    assert out == "The purpose is to: - determine if the estimate needs updating - confirm costs"


def test_strip_repeated_lines_removes_headers_and_page_numbers():
    words = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot"]
    pages = [f"ACME Report 2023\nBody text {w}\nPage {i}" for i, w in enumerate(words)]
    cleaned = strip_repeated_lines(pages)
    assert all("ACME" not in p and "Page" not in p and "Body text" in p for p in cleaned)


def test_dates():
    assert extract_years("In 2023 and 2023, also 1850 and 12345 and 3.2024") == ["2023", "2023"]
    assert extract_period("Results for Q2 2022 and 2021, 2021") == "2022-Q2"
    assert extract_period("2021 2021 2020") == "2021"
    assert extract_period("no dates") is None
    assert doc_date("2024-08", "text 1999") == "2024-08"
    assert doc_date(None, "Published 2019-05-03.") == "2019-05-03"


# period rules come from the repo config (dates.period), so these tests also check the configured word lists
PERIOD_RULES = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yaml").read_text(encoding="utf-8"))[
    "dates"]["period"]


@pytest.mark.parametrize("text, plain, ruled", [
    ("Installed costs, 2010-2023. Costs fell 12% in 2022.", "2010", "2022"),            # range ignored
    ("Capacity reached 18 GW in 2023. The target is 50 GW by 2030 and 70 GW by 2030.", "2030", "2023"),  # target ignored
    ("Costs fell in 2023.\nFigure 4.11 LCOE Source: Wood Mackenzie (2024). (2024)", "2024", "2023"),  # source citation
    ("Costs fell in 2022 (Shields et al. (2023); Musial et al. (2023)).", "2023", "2022"),  # et al. citation ignored
    ("Emissions in 2023 were 55% lower vs 1990 and 30% lower compared to 1990.", "1990", "2023"),  # vs baseline
    ("The share kept increasing to 14% in 2023, after 2022.", "2023", "2023"),          # number breaks the "to" cue
])
def test_extract_period_rules(text, plain, ruled):
    assert extract_period(text) == plain            # no rules: old behaviour (plain counting)
    assert extract_period(text, PERIOD_RULES) == ruled


def test_extract_period_rules_keep_plain_parenthesised_years_and_null_when_all_ignored():
    assert extract_period("Europe (2023) installed 18 GW.", PERIOD_RULES) == "2023"
    assert extract_period("Outlook for 2024-2030, up to 2030.", PERIOD_RULES) is None


def test_token_counter_falls_back_offline_without_raising(caplog):
    get_counter.cache_clear()
    with caplog.at_level(logging.WARNING):
        c = get_counter("definitely/not-a-real-model")
    assert c is approx_count and c("a b c d") == 6
    assert "unavailable" in caplog.text


def test_chunk_paragraphs_budget_overlap_and_oversize_paragraph():
    long = " ".join(f"word{i}." if i % 7 == 6 else f"word{i}" for i in range(300))  # one huge paragraph
    paras = [("Short intro para.", "s1"), (long, "s1"), ("Closing para.", "s2")]
    chunks = chunk_paragraphs(paras, SIZE, OVERLAP, approx_count, RESERVE)
    assert len(chunks) > 3
    assert all(approx_count(t) <= SIZE - RESERVE for t, _ in chunks)
    assert chunks[0][1] == "s1" and chunks[-1][0].endswith("Closing para.")
    # consecutive chunks of the long paragraph share an overlap
    a, b = chunks[1][0].split(), chunks[2][0].split()
    assert b[0] in a[-OVERLAP:]


def test_chunk_rows_never_splits_rows_unless_single_row_too_long():
    rows = [f"Area: A; Year: {2000 + i}; Val: {i}" for i in range(40)]
    out = chunk_rows(rows, SIZE, approx_count, RESERVE)
    assert all(approx_count(t) <= SIZE - RESERVE for t, _, _ in out)
    assert "\n".join(t for t, _, _ in out).split("\n") == rows  # lossless, row-aligned
    assert [a for _, a, _ in out][0] == 0 and out[-1][2] == 39
    huge = "; ".join(f"col{i}: {'v ' * 5}" for i in range(60))
    parts = chunk_rows([huge], SIZE, approx_count, RESERVE)
    assert len(parts) > 1 and all(approx_count(t) <= SIZE - RESERVE for t, _, _ in parts)


# ---------- parsers ----------
def test_pdf_parser(raw):
    p = parse(raw / "A_report.pdf", doc_id="A", pub_date="2023-02")
    assert p.doc.fmt == "pdf" and p.doc.date == "2023-02" and p.doc.meta["n_pages"] == 2
    assert "3.8 GW" in " ".join(t for t, _ in p.paras) and {lbl for _, lbl in p.paras} == {"p. 1", "p. 2"}
    assert not p.warnings


def test_pdf_empty_text_warns(tmp_path):
    make_pdf(tmp_path / "blank.pdf", [[""], [""]])
    assert any("near-empty" in w for w in parse(tmp_path / "blank.pdf").warnings)


def test_html_parser_strips_boilerplate(raw):
    p = parse(raw / "B_page.html", doc_id="B")
    text = " ".join(t for t, _ in p.paras)
    assert p.doc.title == "Offshore Wind Report 2023"
    for junk in ("cookies", "Home | About", "Copyright", "var x"):
        assert junk not in text
    assert "806 MW" in text and "Item one" in text and "South Fork | 132" in text
    assert dict(p.paras)["Vineyard Wind 1 has a capacity of 806 MW in 2023."] == "Offshore wind"
    assert [lbl for t, lbl in p.paras if "Q2 2023" in t] == ["Costs"]


def _html_paras(tmp_path, body):
    f = tmp_path / "t.html"
    f.write_text(f"<html><head><title>T</title></head><body>{body}</body></html>", encoding="utf-8")
    return [t for t, _ in parse(f, doc_id="T").paras]


def test_html_header_inside_article_kept_site_header_dropped(tmp_path):
    paras = _html_paras(tmp_path, """
<header><p>Site wide header with a long tagline that should never be collected</p></header>
<main><article><header class="article-header"><h1>Grid plan published</h1></header>
<p>The operator published its offshore network plan for the North Sea.</p></article></main>""")
    assert "Grid plan published" in paras
    assert not any("Site wide header" in t for t in paras)


def test_html_bare_div_text_kept_when_long_enough(tmp_path):
    long = "Europe installed 19 GW of new wind capacity in 2022 across the region."
    paras = _html_paras(tmp_path, f"""<main>
<div class="col">{long}<p>A paragraph in a block tag.</p>short label</div></main>""")
    assert long in paras and "A paragraph in a block tag." in paras
    assert "short label" not in " ".join(paras)  # loose text under 40 chars outside an article header is dropped
    assert len(paras) == 2  # the block's text is not collected a second time as loose div text


def test_html_short_text_in_article_header_kept(tmp_path):
    paras = _html_paras(tmp_path, """<main><article><header>
<div class="title"><h1>News item</h1></div><div class="meta"><div class="date">23 January 2024</div></div>
</header><p>Body text of the news item goes here.</p></article></main>""")
    assert "23 January 2024" in paras


def test_html_alert_placeholder_dropped(tmp_path):
    paras = _html_paras(tmp_path, """<main>
<div class="alert alert-info"><strong>Interactive Data</strong><br/>Please <a href="#">log in</a> to see this section.</div>
<p>Wind capacity grew strongly in the reporting year across Europe.</p></main>""")
    text = " ".join(paras)
    assert "log in" not in text and "Interactive Data" not in text
    assert "Wind capacity grew strongly in the reporting year across Europe." in paras


def test_html_link_only_text_skipped_but_labelled_link_kept(tmp_path):
    paras = _html_paras(tmp_path, """<main>
<div class="related"><div><a href="#"><span>Preferred Bidder appointment for Hornsea TWO OFTO project</span></a></div></div>
<div class="source"><span><strong>Data source:</strong> U.S. Energy Information Administration,
<a href="#"><em>Monthly Update to the Annual Electric Generator Report</em></a></span></div></main>""")
    text = " ".join(paras)
    assert "Preferred Bidder" not in text
    assert any(t.startswith("Data source: U.S. Energy Information Administration") and "Monthly Update" in t
               for t in paras)


def test_csv_parser_groups_rows_as_sentences(raw):
    p = parse(raw / "C_gen.csv", doc_id="C")
    assert [g.label for g in p.groups] == ["Area=Germany", "Area=France"]
    g = p.groups[0]
    assert g.rows[0].startswith("Area: Germany; Year: 2015; Source: Wind; Generation (TWh): ")
    assert g.periods[:2] == ["2015", "2016"] and p.doc.meta["time_column"] == "Year"


def test_csv_without_key_column_and_empty_cells(tmp_path):
    f = tmp_path / "d.csv"
    f.write_text("Date,Cost,Note\n2020-04-01,5,\n2020-04-02,,x\n", encoding="utf-8")
    p = parse(f)
    assert len(p.groups) == 1 and p.groups[0].label == ""
    assert p.groups[0].rows == ["Date: 2020-04-01; Cost: 5", "Date: 2020-04-02; Note: x"]
    assert p.groups[0].periods == ["2020", "2020"]


def test_json_and_txt_parsers(raw, tmp_path):
    j = parse(raw / "E_data.json", doc_id="E")
    assert j.groups and j.groups[0].rows[0] == "project: X; year: 2020; mw: 10"
    t = parse(raw / "D_notes.txt", doc_id="D")
    assert t.doc.title == "First line title" and t.doc.date == "2021"  # no pub_date -> year found in text
    obj = tmp_path / "o.json"
    obj.write_text(json.dumps({"title": "Cfg", "a": {"b": 1}}), encoding="utf-8")
    po = parse(obj)
    assert po.doc.title == "Cfg" and ("a.b: 1", "") in po.paras


def test_unsupported_extension(tmp_path):
    (tmp_path / "x.xyz").write_text("hi")
    with pytest.raises(ValueError):
        parse(tmp_path / "x.xyz")


# ---------- chunks ----------
def test_make_chunks_ids_periods_sections(raw):
    pc = make_chunks(parse(raw / "C_gen.csv", doc_id="C"), SIZE, OVERLAP, approx_count)
    assert [c.chunk_id for c, _ in pc] == [f"C#{i}" for i in range(len(pc))]
    assert all(approx_count(c.text) <= SIZE - RESERVE for c, _ in pc)
    assert pc[0][0].section.startswith("Area=Germany [2015..") and pc[0][0].period in {str(y) for y in range(2015, 2025)}
    assert pc[0][1]["row_start"] == 0
    pdf_chunks = make_chunks(parse(raw / "A_report.pdf", doc_id="A"), SIZE, OVERLAP, approx_count)
    assert pdf_chunks[0][0].period == "2022" or pdf_chunks[0][0].period == "2023"
    assert pdf_chunks[0][0].section == "p. 1"


# ---------- store / incremental build ----------
def run(tmp_path, raw, **kw):
    return build_mod.build(cfg(tmp_path, raw), **kw)


def test_full_build_covers_all_formats(tmp_path, raw):
    r = run(tmp_path, raw)
    assert r["new"] == 5 and r["skipped"] == 0
    assert set(r["by_fmt"]) == {"pdf", "html", "csv", "txt", "json"}
    s = Store(tmp_path / "index" / "store.jsonl")
    assert len(s.documents()) == 5 and len(s.chunks()) == r["chunks"] > 5
    assert len({c.chunk_id for c in s.chunks()}) == r["chunks"]  # ids unique across docs


def test_rebuild_is_idempotent_and_byte_stable(tmp_path, raw):
    run(tmp_path, raw)
    first = (tmp_path / "index" / "store.jsonl").read_bytes()
    r = run(tmp_path, raw)
    assert r["skipped"] == 5 and r["new"] == r["changed"] == r["removed"] == 0 and not r["added_ids"]
    assert (tmp_path / "index" / "store.jsonl").read_bytes() == first


def test_incremental_add_change_remove_and_hook(tmp_path, raw):
    run(tmp_path, raw)
    seen = []
    build_mod._updaters.append(lambda a, r: seen.append((a, r)))
    try:
        (raw / "F_new.txt").write_text("Brand new doc about 2024 curtailment.", encoding="utf-8")
        r = run(tmp_path, raw)
        assert (r["new"], r["changed"], r["skipped"]) == (1, 0, 5) and seen[-1][0] == ["F#0"]

        (raw / "D_notes.txt").write_text("Edited text 2022.\n", encoding="utf-8")
        r = run(tmp_path, raw)
        assert (r["new"], r["changed"], r["skipped"]) == (0, 1, 5)
        assert seen[-1] == (["D#0"], ["D#0"])

        (raw / "F_new.txt").unlink()
        r = run(tmp_path, raw)
        assert r["removed"] == 1 and seen[-1] == ([], ["F#0"])
        assert "F" not in {d.doc_id for d in Store(tmp_path / "index" / "store.jsonl").documents()}
    finally:
        build_mod._updaters.clear()


def test_config_change_reprocesses_and_force(tmp_path, raw):
    run(tmp_path, raw)
    c = cfg(tmp_path, raw)
    c["chunking"]["size_tokens"] = 32
    assert build_mod.build(c)["changed"] == 5
    assert build_mod.build(c, force=True)["changed"] == 5


def test_sources_csv_supplies_doc_id_and_date(tmp_path, raw):
    (tmp_path / "s.csv").write_text("doc_id,filename,format,pub_date\nP99,D_notes.txt,txt,2024-08\n", encoding="utf-8")
    c = cfg(tmp_path, raw)
    c["paths"]["sources"] = str(tmp_path / "s.csv")
    build_mod.build(c)
    d = {x.doc_id: x for x in Store(tmp_path / "index" / "store.jsonl").documents()}
    assert d["P99"].date == "2024-08"


# ---------- HTML cleanup (nav menus, h1-h3 sections) ----------
NAV_HTML = """<html><head><title>EIA Today</title></head><body>
<div class="header"><div id="page-sub-nav" class="sub-navigation"><ul class="left-nav">
<li class="dropdown-analysis"><a>Recent articles</a></li><li><a>Browse by tag</a></li>
<li><a>Prices</a></li><li><a>Archive</a></li><li><a>About</a></li></ul></div></div>
<div class="content"><p>Intro before any heading.</p>
<h1>Plans</h1><p>Developers plan 6 GW through 2029.</p><h4>Minor note</h4><p>Stays in Plans.</p>
<h2>History</h2><p>Block Island began in 2016.</p></div></body></html>"""


def test_html_menus_removed_and_sections_never_crossed(tmp_path):
    f = tmp_path / "nav.html"
    f.write_text(NAV_HTML, encoding="utf-8")
    parsed = parse(f, doc_id="N")
    text = " ".join(t for t, _ in parsed.paras)
    for junk in ("Recent articles", "Browse by tag", "Prices", "Archive", "About"):
        assert junk not in text
    assert [lbl for t, lbl in parsed.paras if t in ("Minor note", "Stays in Plans.")] == ["Plans", "Plans"]  # h4 no split
    chunks = [c for c, _ in make_chunks(parsed, SIZE, OVERLAP, approx_count)]
    assert [c.section for c in chunks] == ["", "Plans", "History"]  # one chunk per section, none spanning a heading
    assert "Block Island" not in chunks[1].text and "Developers plan" not in chunks[2].text


def test_html_content_wrapper_with_navigation_in_class_is_kept(tmp_path):
    f = tmp_path / "wrap.html"
    f.write_text('<html><body><main><div class="inpage-navigation-container"><h1>Offshore</h1>'
                 '<p>Content that must survive.</p></div></main></body></html>', encoding="utf-8")
    assert [t for t, _ in parse(f, doc_id="W").paras] == ["Offshore", "Content that must survive."]


def test_require_exact_tokenizer_fails_loudly_and_counter_is_recorded(tmp_path, raw):
    c = cfg(tmp_path, raw)  # model name is fake, so only the word-based estimate is available
    c["chunking"]["require_exact_tokenizer"] = True
    with pytest.raises(RuntimeError, match="require_exact_tokenizer"):
        build_mod.build(c)
    assert not (tmp_path / "index" / "store.jsonl").exists()  # nothing written when the guard trips
    c["chunking"]["require_exact_tokenizer"] = False
    build_mod.build(c)
    docs = Store(tmp_path / "index" / "store.jsonl").documents()
    assert {d.meta["chunk_counter"] for d in docs} == {"approx_word_x1.3"}

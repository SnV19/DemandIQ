"""Optional real-browser test (needs `pip install playwright && playwright install chromium`).

Starts the actual Streamlit server and drives it like a user: landing page, sample data, file upload, sidebar buttons,
dataset switching, forecasting, downloads. Skipped automatically when Playwright/Chromium is unavailable.
"""
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

pw = pytest.importorskip("playwright.sync_api")
ROOT = Path(__file__).resolve().parent.parent
DATA = Path(__file__).parent / "test_datasets"


def free_port():
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def server():
    port = free_port()
    proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app.py", "--server.port", str(port), "--server.headless", "true",
                             "--browser.gatherUsageStats", "false"], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://localhost:{port}"
    for _ in range(60):
        try:
            if urllib.request.urlopen(url + "/_stcore/health", timeout=2).read() == b"ok":
                break
        except Exception:  # noqa: BLE001
            time.sleep(1)
    else:
        proc.kill()
        pytest.skip("Streamlit server did not start")
    yield url
    proc.terminate()
    proc.wait(timeout=15)


@pytest.fixture(scope="module")
def page(server):
    with pw.sync_playwright() as p:
        try:
            browser = p.chromium.launch()
        except Exception as exc:  # noqa: BLE001
            pytest.skip(f"Chromium not available: {exc}")
        ctx = browser.new_context(viewport={"width": 1440, "height": 1000}, accept_downloads=True)
        pg = ctx.new_page()
        pg.errors = []
        pg.on("console", lambda m: pg.errors.append(m.text) if m.type == "error" else None)
        pg.on("pageerror", lambda e: pg.errors.append(str(e)))
        pg.goto(server)
        yield pg
        browser.close()


def wait_text(pg, text, timeout=90_000):
    pg.wait_for_selector(f"text={text}", timeout=timeout)


def nav(pg, title):
    pg.click(f"[data-testid='stSidebarNav'] >> text={title}")
    time.sleep(1.5)


def test_full_user_journey(page, tmp_path):
    pg = page
    wait_text(pg, "Turn Sales Data Into Smarter Decisions.")
    pg.click("text=Explore sample data")
    wait_text(pg, "$2.3M")
    wait_text(pg, "Sample dataset")

    # every page renders for the sample dataset
    for title in ("Sales Analytics", "Anomaly Detection", "Demand Segmentation", "Business Insights", "Data Explorer"):
        nav(pg, title)
        pg.wait_for_selector("[data-testid='stMain']")
        assert not pg.locator("[data-testid='stException']").count(), title

    # forecasting through the UI
    nav(pg, "Sales Forecasting")
    pg.click("button:has-text('Run forecast')")
    wait_text(pg, "Recommended", 150_000)
    with pg.expect_download() as dl:
        pg.click("button:has-text('Download CSV')")
    assert "Forecast" in Path(dl.value.path()).read_text(encoding="utf-8")

    # upload a file with different column names, using the real file chooser
    pg.click("[data-testid='stSidebar'] button:has-text('Upload new')")
    wait_text(pg, "Which datasets work?")
    pg.set_input_files("input[type='file']", str(DATA / "renamed_columns.csv"))
    wait_text(pg, "Auto-detected")
    wait_text(pg, "Data quality report")
    pg.click("button:has-text('Confirm and analyse')")
    wait_text(pg, "Uploaded dataset")
    wait_text(pg, "renamed_columns.csv")
    assert "$2.3M" not in pg.inner_text("[data-testid='stMain']")        # sample numbers are gone

    # old forecast must not be visible for the new dataset
    nav(pg, "Sales Forecasting")
    wait_text(pg, "Ready when you are")

    # sidebar: back to sample and back to the upload
    pg.click("[data-testid='stSidebar'] button:has-text('Use sample')")
    nav(pg, "Overview")
    wait_text(pg, "$2.3M")
    pg.click("[data-testid='stSidebar'] button:has-text('Back to my upload')")
    nav(pg, "Overview")
    wait_text(pg, "renamed_columns.csv")
    assert "$2.3M" not in pg.inner_text("[data-testid='stMain']")

    # PDF report download for the uploaded data only
    nav(pg, "Data Explorer")
    pg.click("[role='tab']:has-text('Exports')")
    pg.click("button:has-text('Generate PDF report')")
    wait_text(pg, "Download report (PDF)", 240_000)
    with pg.expect_download() as dl:
        pg.click("button:has-text('Download report (PDF)')")
    assert Path(dl.value.path()).read_bytes()[:5] == b"%PDF-"

    # reset returns to the landing page
    pg.click("[data-testid='stSidebar'] button:has-text('Reset')")
    wait_text(pg, "Turn Sales Data Into Smarter Decisions.")
    bad = [e for e in pg.errors if "favicon" not in e.lower() and "Failed to load resource" not in e]
    assert not bad, bad

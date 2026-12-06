"""Chrome regression against a running Streamlit instance."""
import argparse
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def check(page, url):
    page.goto(url)
    page.locator(".st-key-home_start button").click()
    for index, side in enumerate("ab"):
        page.locator("input[type=file]").nth(index).set_input_files(
            ROOT / "data/pairs/06-dollhouse" / f"image_{side}.png"
        )
    start = page.locator(".st-key-arena_start_game button")
    expect(start).to_be_enabled(timeout=20000)
    page.get_by_text("Advanced Processing Settings", exact=True).click()
    kernel = page.locator(".st-key-processing_kernel").get_by_role("combobox")
    area = page.locator(".st-key-processing_area").get_by_role("spinbutton")
    reset = page.get_by_role("button", name="Reset to defaults")
    proposals = page.get_by_text("Detected Difference Regions", exact=True).locator(
        "xpath=ancestor::*[@data-testid='stMetric'][1]"
    )

    def expect_regions(count):
        page.get_by_role("tab", name="🔬 DIP Pipeline & Technical Analysis", exact=True).click()
        expect(proposals.get_by_test_id("stMetricValue")).to_have_text(str(count))
        page.get_by_role("tab", name="🎮 Playable Detective Game", exact=True).click()

    expect_regions(15)
    kernel.click()
    page.get_by_role("option", name="5 \u00d7 5", exact=True).click()
    expect_regions(13)
    expect(area).to_have_value("30")
    reset.click()
    expect_regions(15)

    area.fill("60")
    area.press("Enter")
    expect_regions(11)
    expect(kernel).to_have_value("11 \u00d7 11")
    reset.click()
    expect_regions(15)
    expect(area).to_have_value("30")

    start.click()
    expect(kernel).to_be_disabled()
    expect(area).to_be_disabled()
    expect(reset).to_be_disabled()
    page.get_by_role("button", name="Reveal Answers", exact=False).click()
    expect(kernel).to_be_enabled()
    expect(area).to_be_enabled()
    print("Dollhouse: default 15, kernel-only 13, area-only 11; reset and round lock PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8501")
    parser.add_argument("--chrome")
    args = parser.parse_args()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=args.chrome)
        check(browser.new_page(viewport={"width": 1510, "height": 1050}), args.url)
        browser.close()

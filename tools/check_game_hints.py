"""Run the hint regression against a live Streamlit server using Chrome."""

import argparse
from time import monotonic

from playwright.sync_api import expect, sync_playwright

from check_game_canvas import click_center, measure_panels, production_pair


def open_bird(page, url, level):
    page.goto(url)
    page.locator(f".st-key-home_{level} button").click()
    page.locator(".st-key-home_start button").click()
    page.get_by_text("Choose a demonstration pair", exact=True).click()
    expect(page.get_by_text("0 / 5", exact=True)).to_be_visible()
    page.locator(".st-key-arena_start_game button").click()
    frame = page.locator('iframe[title*="recognition_pair"]').last.content_frame
    expect(frame.locator("#pair.active")).to_be_visible()
    return frame


def buy(page, stage, cost):
    hint = page.locator(".st-key-request_hint button")
    expect(hint).to_contain_text(f"Stage {stage} (-{cost} pts)")
    hint.click()
    expect(page.get_by_text(f"Current stage: {stage}", exact=False)).to_be_visible()


def easy_displacement(browser, url):
    page = browser.new_page(viewport={"width": 1510, "height": 970})
    frame = open_bird(page, url, "easy")
    panels = (frame.locator("#image-a"), frame.locator("#image-b"))
    bird = production_pair("01-bird")
    shape, boxes = bird["image_a"].shape, bird["boxes"]
    for index in range(3):
        click_center(panels[index % 2], shape, boxes[index])
        expect(page.get_by_text(f"{index + 1} / 5", exact=True)).to_be_visible()
    buy(page, 1, 10)
    expect(page.get_by_text("Look in the bottom-right area.", exact=True)).to_be_visible()
    expect(frame.locator(".hint")).to_have_count(0)
    expect(page.get_by_text("290 pts", exact=True)).to_be_visible()
    buy(page, 2, 20)
    expect(page.get_by_text("A small detail may have changed its position", exact=False)).to_be_visible()
    expect(frame.locator(".hint")).to_have_count(0)
    expect(page.get_by_text("270 pts", exact=True)).to_be_visible()
    buy(page, 3, 40)
    expect(frame.locator(".hint")).to_have_count(4)
    assert frame.locator(".hint").first.evaluate("el => getComputedStyle(el).borderTopStyle") == "dashed"
    expect(page.get_by_text("230 pts", exact=True)).to_be_visible()
    expect(page.get_by_text("3 / 5", exact=True)).to_be_visible()
    expect(page.locator(".st-key-request_hint button")).to_be_disabled()
    expect(page.locator(".st-key-move_hint button")).to_be_enabled()

    page.locator(".st-key-toggle_cinema_view button").click()
    page.set_viewport_size({"width": 430, "height": 850})
    page.wait_for_function("""() => {
        const frame = document.querySelector('iframe[title*="recognition_pair"]');
        return frame?.clientWidth >= innerWidth * .85 && frame.clientWidth <= innerWidth;
    }""")
    measure_panels(page, panels)
    expect(page.get_by_text("230 pts", exact=True)).to_be_visible()
    click_center(panels[1], shape, boxes[4])
    expect(page.get_by_text("4 / 5", exact=True)).to_be_visible()
    expect(frame.locator(".hint")).to_have_count(0)
    expect(page.get_by_text("330 pts", exact=True)).to_be_visible()
    buy(page, 1, 10)
    click_center(panels[0], shape, boxes[5])
    expect(page.get_by_text("Case Solved!", exact=False)).to_be_visible()
    expect(frame.locator(".hint")).to_have_count(0)
    expect(page.locator(".st-key-request_hint button")).to_be_disabled()
    page.locator(".st-key-arena_start_game button").click()
    expect(page.get_by_text("Hints remaining: 5", exact=False)).to_be_visible()
    expect(page.get_by_text("0 / 5", exact=True)).to_be_visible()
    buy(page, 1, 10)
    page.set_viewport_size({"width": 1510, "height": 970})
    page.locator(".st-key-toggle_cinema_view button").click()
    page.get_by_role("combobox").click()
    page.get_by_role("option", name="A Walk in the Park").click()
    expect(page.get_by_text("Hints remaining: 5", exact=False)).to_be_visible()
    expect(page.locator(".st-key-request_hint button")).to_be_disabled()
    expect(frame.locator(".hint")).to_have_count(0)
    page.close()
    print("Easy: stages/costs, grouped overlays, narrow mapping, completion, restart, and pair-change reset PASS")


def hard(browser, url):
    page = browser.new_page()
    frame = open_bird(page, url, "hard")
    buy(page, 1, 30)
    buy(page, 2, 50)
    expect(frame.locator(".hint")).to_have_count(0)
    expect(page.locator(".st-key-request_hint button")).to_be_disabled()
    page.locator(".st-key-move_hint button").click()
    expect(page.get_by_text("Hints remaining: 0", exact=False)).to_be_visible()
    expect(page.locator(".st-key-request_hint button")).to_be_disabled()
    expect(page.get_by_text("0 pts", exact=True)).to_be_visible()
    page.close()
    print("Hard: Stage 3 blocked, next eligible target, allowance and zero floor PASS")


def medium_timeout(browser, url):
    page = browser.new_page()
    started = monotonic()
    frame = open_bird(page, url, "mid")
    for stage, price in enumerate((20, 35, 60), 1):
        buy(page, stage, price)
    expect(frame.locator(".hint")).to_have_count(2)
    expect(page.get_by_text("Time's Up!", exact=False)).to_be_visible(timeout=70000)
    expect(frame.locator(".hint")).to_have_count(0)
    expect(page.locator(".st-key-request_hint button")).to_be_disabled()
    assert 55 <= monotonic() - started < 80
    page.close()
    print("Medium: real countdown continued during hints; timeout cleared outlines PASS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8501")
    parser.add_argument("--chrome")
    args = parser.parse_args()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=args.chrome)
        easy_displacement(browser, args.url)
        hard(browser, args.url)
        medium_timeout(browser, args.url)
        browser.close()


if __name__ == "__main__":
    main()

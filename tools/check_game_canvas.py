"""Exercise the live game in Chrome. Start Streamlit, install playwright, then run this file."""

import argparse
from pathlib import Path
import sys

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from integration.game_interaction import hit_region
from integration.game_targets import gameplay_target_ids
from integration.gameplay import decode_png, detect_game_pair

PAIRS = ("04-big-ben", "01-bird", "09-underwater", "06-dollhouse")


def production_pair(name):
    folder = ROOT / "data/pairs" / name
    return detect_game_pair(*(decode_png((folder / f"image_{side}.png").read_bytes()) for side in "ab"))


def measure_panels(page, panels):
    for panel in panels:
        expect(panel).to_be_visible()
    # Sample both panels in one browser layout flush, including during resizes.
    left, right, aspect = panels[0].evaluate("""img => {
        const rect = el => {
            const {x, y, width, height} = el.getBoundingClientRect();
            return {x, y, width, height};
        };
        return [rect(img), rect(document.getElementById("image-b")),
                img.naturalWidth / img.naturalHeight];
    }""")
    assert abs(left["width"] - right["width"]) < 0.1, (left, right)
    assert abs(left["height"] - right["height"]) < 0.1, (left, right)
    assert abs(left["y"] - right["y"]) < 0.1, (left, right)
    assert abs(left["width"] / left["height"] - aspect) < 0.002, left
    assert page.evaluate("""() => {
        const el = document.querySelector('[data-testid="stMain"]');
        return el.scrollWidth <= el.clientWidth + 1;
    }""")
    return left


def click_center(panel, shape, box):
    panel.scroll_into_view_if_needed()
    position = panel.bounding_box()
    x, y, w, h = box
    panel.click(position={"x": (x + w / 2) * position["width"] / shape[1],
                          "y": (y + h / 2) * position["height"] / shape[0]})


def missed_point(panel, shape, boxes):
    size = panel.bounding_box()
    for x in range(10, int(size["width"]) - 10, 12):
        for y in range(10, int(size["height"]) - 10, 12):
            if hit_region({"side": "a", "x": x, "y": y, "width": size["width"],
                           "height": size["height"]}, shape, boxes) is None:
                return {"x": x, "y": y}
    raise AssertionError("No blank location in the image")


def check_game(page, url, screenshots):
    page.goto(url)
    page.locator(".st-key-home_hard button").click()
    page.locator(".st-key-home_start button").click()
    page.get_by_text("Choose a demonstration pair", exact=True).click()
    frame = page.frame_locator('iframe[title*="recognition_pair"]')
    panels = [frame.locator(f"#image-{side}") for side in "ab"]
    start = page.locator(".st-key-arena_start_game button")

    for name in PAIRS:
        if name == "06-dollhouse":
            page.get_by_text("Upload a PNG pair", exact=True).click()
            inputs = page.locator("input[type=file]")
            for index, side in enumerate("ab"):
                inputs.nth(index).set_input_files(ROOT / "data/pairs" / name / f"image_{side}.png")
        else:
            page.get_by_role("combobox").click()
            labels = {"04-big-ben": "London Calling", "01-bird": "The Little Bird",
                      "09-underwater": "Under the Sea"}
            page.get_by_role("option", name=labels[name]).click()
        check_pair(page, frame, panels, start, name, screenshots)


def check_pair(page, frame, panels, start, name, screenshots):
    result = production_pair(name)
    shape, boxes = result["image_a"].shape, result["boxes"]
    target_ids = gameplay_target_ids(result["image_a"], result["image_b"], result["binary_mask"], boxes)
    count = len(set(target_ids))
    expect(page.get_by_text(f"0 / {count}", exact=True)).to_be_visible()
    iframe = page.locator('iframe[title*="recognition_pair"]')
    page.wait_for_function("""size => {
        const frames = document.querySelectorAll('iframe[title*="recognition_pair"]');
        const img = frames.length === 1 && frames[0].contentDocument?.querySelector('#image-a');
        return img && img.naturalHeight === size[0] && img.naturalWidth === size[1];
    }""", arg=shape[:2])
    desktop = measure_panels(page, panels)
    start.click()
    expect(iframe).to_have_count(1)
    expect(frame.locator("#pair.active")).to_be_visible()
    expect(frame.locator(".marker")).to_have_count(0)
    if name == "04-big-ben":
        page.get_by_role("tab", name="DIP Pipeline & Technical Analysis", exact=False).click()
        expect(page.get_by_text("Detection maps are available after the round.")).to_be_visible()
        page.get_by_role("tab", name="Playable Detective Game", exact=False).click()
        expect(frame.locator("#pair.active")).to_be_visible()
    click_center(panels[0], shape, boxes[0])
    expect(page.get_by_text(f"1 / {count}", exact=True)).to_be_visible()
    expect(page.get_by_text("200 pts", exact=True)).to_be_visible()
    expect(frame.locator('.found[data-region-id="0"]')).to_have_count(2)
    click_center(panels[1], shape, boxes[0])
    click_center(panels[1], shape, boxes[1])
    expect(page.get_by_text(f"2 / {count}", exact=True)).to_be_visible()
    expect(page.get_by_text("400 pts", exact=True)).to_be_visible()
    expect(frame.locator(".found")).to_have_count(4)
    for score, panel in zip((360, 320), panels):
        panel.click(position=missed_point(panel, shape, boxes))
        expect(page.get_by_text(f"{score} pts", exact=True)).to_be_visible()
        expect(page.get_by_text("That was not a difference.", exact=False)).to_be_visible()
        expect(frame.locator(".marker")).to_have_count(4)
    if name == "04-big-ben":
        if screenshots:
            screenshots.mkdir(parents=True, exist_ok=True)
            page.locator('[data-testid="stMain"]').evaluate("node => node.scrollTop = 0")
            page.screenshot(path=str(screenshots / "big-ben-after.png"))
        page.locator(".st-key-toggle_cinema_view button").click()
        expect(page.get_by_role("button", name="EXIT CINEMA VIEW", exact=False)).to_be_visible()
        cinema = measure_panels(page, panels)
        assert cinema["width"] >= desktop["width"]
        if screenshots:
            screenshots.mkdir(parents=True, exist_ok=True)
            page.screenshot(path=str(screenshots / "big-ben-cinema.png"))
        for width in (1024, 430, 1920):
            page.set_viewport_size({"width": width, "height": 1000})
            # Streamlit forwards the viewport change to the iframe asynchronously.
            page.wait_for_function("""() => {
                const iframe = document.querySelector('iframe[title*="recognition_pair"]');
                const pair = iframe?.contentDocument?.querySelector('#pair');
                return pair && iframe.clientWidth >= innerWidth * 0.85
                    && iframe.clientWidth <= innerWidth
                    && iframe.clientHeight + 1 >= pair.offsetHeight;
            }""")
            current = measure_panels(page, panels)
            if width == 430:
                click_center(panels[0], shape, boxes[2])
                expect(page.get_by_text(f"3 / {count}", exact=True)).to_be_visible()
            print(f"{name}: {width}px viewport, {current['width']:.2f}x{current['height']:.2f} panels")
        page.locator(".st-key-toggle_cinema_view button").click()
        expect(page.get_by_role("button", name="EXPAND IMAGES", exact=False)).to_be_visible()
    found_regions = 3 if name == "04-big-ben" else 2
    if name == "01-bird":
        target = next(target for target in target_ids if target_ids.count(target) == 2)
        first, second = (index for index, value in enumerate(target_ids) if value == target)
        click_center(panels[1], shape, boxes[second])
        expect(page.get_by_text(f"3 / {count}", exact=True)).to_be_visible()
        expect(frame.locator(f'.found[data-target-id="{target}"]')).to_have_count(4)
        click_center(panels[0], shape, boxes[first])
        expect(page.get_by_text("520 pts", exact=True)).to_be_visible()
        expect(page.get_by_text(f"3 / {count}", exact=True)).to_be_visible()
        found_regions = 4
        print("01-bird: opposite displacement sites and panels share one scored target")
    page.get_by_role("button", name="Reveal Answers").click()
    expect(frame.locator(".found")).to_have_count(2 * found_regions)
    expect(frame.locator(".missed")).to_have_count(2 * (len(boxes) - found_regions))
    print(f"{name}: {desktop['width']:.2f}x{desktop['height']:.2f} desktop panels, scoring and markers PASS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8501")
    parser.add_argument("--chrome", help="Path to Chrome; otherwise use Playwright Chromium")
    parser.add_argument("--screenshots", type=Path)
    args = parser.parse_args()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=args.chrome)
        page = browser.new_page(viewport={"width": 1920, "height": 1550})
        check_game(page, args.url, args.screenshots)
        browser.close()


if __name__ == "__main__":
    main()

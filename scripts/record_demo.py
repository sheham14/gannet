"""Silent, captioned ~90 s phone-sized recording of the live demo (Step 19 backup), driven by a headless browser.

    python scripts/record_demo.py outputs/demo/video        # writes a .webm into that folder
    ffmpeg -i outputs/demo/video/<name>.webm -c:v libx264 -pix_fmt yuv420p -movflags +faststart outputs/demo/gannet-demo-backup.mp4

Needs Playwright with Chromium, kept outside the project environment:
    uv venv ~/pw && VIRTUAL_ENV=~/pw uv pip install playwright==1.48.0 imageio-ffmpeg && ~/pw/bin/playwright install chromium
(imageio-ffmpeg bundles an ffmpeg binary). On WSL without libasound2, extract it from `apt-get download libasound2t64`
and put its lib folder on LD_LIBRARY_PATH. The live run in the middle uses the server's CPU, about 19 s.
Re-record after any UI change so the backup matches the site.
"""
import sys
import time

from playwright.sync_api import sync_playwright

BASE = "https://gannet-sheham.northcentralus.cloudapp.azure.com"
OUT = sys.argv[1]
W, H = 430, 932

CAPTION_JS = """(text) => {
  let el = document.getElementById('demo-caption');
  if (!el) {
    el = document.createElement('div');
    el.id = 'demo-caption';
    Object.assign(el.style, {position: 'fixed', left: '10px', right: '10px', bottom: '14px', zIndex: 9999,
      background: 'rgba(3,10,16,.92)', color: '#e6f0f5', border: '1px solid #2fb6ff', borderRadius: '10px',
      padding: '10px 12px', font: '600 15px/1.35 system-ui, sans-serif', transition: 'opacity .3s', pointerEvents: 'none'});
    document.body.appendChild(el);
  }
  el.textContent = text;
}"""

t0 = time.time()


def log(msg):
    print(f"{time.time() - t0:5.1f}s {msg}", flush=True)


def centre(locator, block="center"):
    """Smooth-scroll an element to the middle of the screen (the caption covers the bottom)."""
    locator.evaluate(f"el => el.scrollIntoView({{block: '{block}', behavior: 'smooth'}})")


with sync_playwright() as p:
    browser = p.chromium.launch()
    ctx = browser.new_context(viewport={"width": W, "height": H}, device_scale_factor=2,
                              record_video_dir=OUT, record_video_size={"width": W, "height": H})
    page = ctx.new_page()
    cap = lambda text: page.evaluate(CAPTION_JS, text)

    page.goto(f"{BASE}/#/control")
    page.wait_for_timeout(1500)
    cap("Gannet: finds people in the water in drone footage, for a human operator to confirm.")
    page.wait_for_timeout(3000)
    log("start mission")
    page.get_by_role("button", name="Start mission").click()
    cap("A mission replays a real drone flight. The fine-tuned model's alerts appear frame by frame.")
    page.wait_for_function("document.querySelector('.status')?.textContent === 'completed'", timeout=60000)
    page.wait_for_timeout(800)

    log("review")
    cap("Swimmers come first. Each alert has a zoomed crop: a 30 px swimmer is invisible on a phone-sized 4K frame.")
    centre(page.locator("ul.alerts"), "start")
    page.wait_for_timeout(2500)
    page.get_by_role("button", name="Confirm").first.click()
    page.wait_for_timeout(1200)
    cap("Confirm or dismiss. Every decision goes into an audit log; the model's prediction is never changed.")
    page.get_by_role("button", name="Dismiss").first.click()
    page.wait_for_timeout(2500)

    log("slider")
    centre(page.locator("section.controls"))
    cap("The threshold slider shows measured numbers from held-out flights, not guesses.")
    slider = page.locator("input[type=range]")
    for v in ["0.6", "0.75", "0.4"]:
        slider.fill(v)
        page.wait_for_timeout(1300)

    log("live run")
    page.get_by_role("button", name="Frame 12").click()
    page.wait_for_timeout(800)
    centre(page.locator("section.live"))
    cap("Replays are precomputed. 'Run live' sends this frame through the model on the server, right now.")
    page.wait_for_timeout(2000)
    page.get_by_role("button", name="Run live on this frame").click()
    page.wait_for_selector(".pipeline", timeout=30000)
    page.wait_for_timeout(300)
    centre(page.locator(".pipeline .frame"), "start")
    cap("The 4K frame is cut into 15 overlapping tiles so small swimmers keep their pixels. Tiles finish one by one.")
    page.wait_for_selector(".seg button:has-text('Before merge')", timeout=90000)
    cap("Boats seen by two tiles (white, t3/t8) are fused into one box: no double alerts.")
    page.wait_for_timeout(3500)
    centre(page.locator(".badge"))
    cap("Live result matches the replay: about 19 s per 4K frame on a 4-core CPU, no GPU.")
    page.wait_for_timeout(3000)

    log("history")
    page.goto(f"{BASE}/#/history")
    page.wait_for_timeout(1200)
    page.locator("ul.history a").first.click()
    cap("History: each mission's timestamped audit log of operator decisions.")
    page.wait_for_timeout(3500)

    log("model")
    page.goto(f"{BASE}/#/model")
    page.wait_for_timeout(1500)
    cap("On flights it never saw: 80% of swimmers found, vs 19% for the off-the-shelf model.")
    page.wait_for_timeout(3500)
    centre(page.locator("section.panel", has_text="Choosing the alert threshold"), "start")
    cap("The alert threshold was chosen on separate flights to favour finding swimmers over avoiding false alarms.")
    page.wait_for_timeout(3500)
    centre(page.locator("section.panel", has_text="Is IoU 0.5 too strict"), "start")
    cap("At the same false-alarm budget, the tiled model finds the most swimmers.")
    page.wait_for_timeout(3500)
    centre(page.locator("section.panel", has_text="Where it fails"), "start")
    cap("Error analysis: most misses are box-edge disagreements; the dataset even has shifted labels.")
    page.wait_for_timeout(3500)
    fog = page.locator("section.panel", has_text="Simulated fog")
    centre(fog, "start")
    cap("Simulated fog: swimmers fade before boats. Heavy fog costs a third of the swimmers found.")
    page.wait_for_timeout(2000)
    centre(fog.locator("h3").first, "start")
    page.wait_for_timeout(3500)
    cap("Gannet · Faster R-CNN fine-tuned on SeaDronesSee · ONNX · FastAPI · PostgreSQL · React · Azure")
    page.wait_for_timeout(3000)
    log("done")
    ctx.close()
    browser.close()

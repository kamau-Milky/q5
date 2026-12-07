import sys
import logging
from playwright.sync_api import sync_playwright

logging.basicConfig(level=logging.DEBUG)

def test_openalex():
    print("Testing goto on scirp.org with domcontentloaded...")
    sys.stdout.flush()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
        print("Navigating...")
        sys.stdout.flush()
        try:
            page.goto("https://www.scirp.org/index", timeout=30000, wait_until="domcontentloaded")
            print("Navigation successful.")
            page.wait_for_timeout(2000)
            html = page.content()
            print(f"HTML length: {len(html)}")
        except Exception as e:
            print(f"Exception: {e}")
        finally:
            browser.close()

if __name__ == "__main__":
    test_openalex()

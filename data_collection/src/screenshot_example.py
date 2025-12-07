from playwright.sync_api import sync_playwright

def run():
    # Define the URL and output filename
    url = "https://tr.wikipedia.org/wiki/%C4%B0stanbul"
    output_file = "wiki_ss_css.png"
    print(f"Starting screenshot process for: {url}")
 
    # Use the sync_playwright context manager
    with sync_playwright() as p:
        # Launch Chromium browser
        browser = p.chromium.launch()
        # Create a new page
        page = browser.new_page()
        # Navigate to the URL
        page.goto(url)

        page.add_style_tag(content="""
        .reflist { 
            display: none !important; 
        }
                           
        .navbox { 
            display: none !important; 
        }
    """)

        print("Navigation complete. Taking screenshot...")
        # Take the screenshot, capturing the entire scrollable page
        page.screenshot(path=output_file, full_page=True, scale="css")
        print(f"✅ Screenshot saved successfully as: {output_file}")
        # Close the browser
        browser.close()
 
run()
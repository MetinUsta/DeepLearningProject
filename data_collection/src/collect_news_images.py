import pandas as pd
from playwright.sync_api import sync_playwright, BrowserContext
from tqdm import tqdm
import os

UBLOCK_PATH = "/PATH/TO/UBLOCK/EXTENSION" # Replace with actual path to uBlock extension

class NewsImageCollector:
    def __init__(self, dataframe: pd.DataFrame, *, output_folder: str, overwrite_existing: bool = False) -> None:
        self.dataframe = dataframe
        self.output_folder = output_folder
        self.overwrite_existing = overwrite_existing

        os.makedirs(self.output_folder, exist_ok=True)
        self.existing_files = set(os.listdir(self.output_folder))

    def get_page_image(self, context: BrowserContext, url: str, output_file: str) -> None:
            page = context.new_page()

            try:
                page.goto(url, wait_until="networkidle")

                page.add_style_tag(content="""
                .reflist { 
                    display: none !important; 
                }
                                
                .navbox { 
                    display: none !important; 
                }
            """)
                
                output_path = f"{self.output_folder}/{output_file}"
                page.screenshot(path=output_path, full_page=True, scale="css")

            finally:
                page.close()

    def collect_images(self) -> None:
        with sync_playwright() as p:
            context = p.chromium.launch_persistent_context(
                user_data_dir="pw-profile",
                headless=False,
                args=[
                    f"--disable-extensions-except={UBLOCK_PATH}",
                    f"--load-extension={UBLOCK_PATH}",
                ],
            )
            context.add_cookies([
                {
                    "name": "__cmpcccx70166",
                    "value": "$COOKIE_VALUE$", # Replace with actual cookie value
                    "domain": ".dw.com",
                    "path": "/",
                },
                {
                    "name": "__cmpconsentx70166",
                    "value": "$COOKIE_VALUE$", # Replace with actual cookie value
                    "domain": ".dw.com",
                    "path": "/",
                },
            ])

            try:
                for _, row in tqdm(self.dataframe.iterrows(), total=len(self.dataframe)):
                    url = row["url"].strip()

                    name_part = url.rstrip("/").rsplit("/", 1)[-1]
                    output_file = f"{name_part}.png"

                    if not self.overwrite_existing and output_file in self.existing_files:
                        continue

                    try:
                        self.get_page_image(context, url, output_file)
                    except Exception as e:
                        print(f"❌ Error for {url}: {e}")
            finally:
                context.close()

if __name__ == "__main__":
    # Example dataframe
    data = pd.read_csv('input/urls.csv')
    
    output_folder="output/"

    collector = NewsImageCollector(data, output_folder=output_folder)
    collector.collect_images()
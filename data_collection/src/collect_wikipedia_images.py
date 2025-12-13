import pandas as pd
from playwright.sync_api import sync_playwright, BrowserContext
from tqdm import tqdm
import os

class WikipediaImageCollector:
    def __init__(self, dataframe: pd.DataFrame, *, output_folder: str, overwrite_existing: bool = False) -> None:
        self.dataframe = dataframe
        self.output_folder = output_folder
        self.overwrite_existing = overwrite_existing

        os.makedirs(self.output_folder, exist_ok=True)
        self.existing_files = set(os.listdir(self.output_folder))


    
    def get_page_image(self, context: BrowserContext, url: str, output_file: str) -> None:
            page = context.new_page()

            try:
                page.goto(url)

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
            # Launch Chromium browser
            browser = p.chromium.launch()
            context = browser.new_context()
            try:
                for _, row in tqdm(self.dataframe.iterrows(), total=len(self.dataframe)):
                    if not self.overwrite_existing and f"{row['article_title'].replace(' ', '_')}.png" in self.existing_files:
                        continue
                    title = row['article_title']
                    url = f"https://tr.wikipedia.org/wiki/{title.replace(' ', '_')}"
                    output_file = f"{title.replace(' ', '_')}.png"
                    try:
                        self.get_page_image(context, url, output_file)
                    except Exception as e:
                        print(f"❌ Error for {title}: {e}")
            finally:
                context.close()
                browser.close()

if __name__ == "__main__":
    # Example dataframe
    data = pd.read_csv(r'C:\Users\pc\Desktop\Projects\Masters\deep_learning\Project\data_collection\input\cleaned_article_contents_w_classes.csv')
    output_folder=r"C:\Users\pc\Desktop\Projects\Masters\deep_learning\Project\data_collection\output\raw_images"

    collector = WikipediaImageCollector(data, output_folder=output_folder)
    collector.collect_images()
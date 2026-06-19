import cloudscraper
from bs4 import BeautifulSoup
import time
import os
import re
import urllib.parse

COOKIES = {
    'a': 'f5c4cd6e-d1e2-4c46-a16b-184221b0b630',
    'b': 'f643f513-b082-4020-810e-da7d948f231b'
}

OUTPUT_DIR = "scraped_images"
DELAY = 2.5
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}

class FATool:
    def __init__(self):
        self.scraper = cloudscraper.create_scraper()
        self.base_url = "https://www.furaffinity.net"

    def search_images(self, tags, max_pages=1):
        submission_urls = []
        tag_list = tags.split()
        if not tag_list: return []

        raw_query = "@keywords " + " ".join(tag_list)
        encoded_query = urllib.parse.quote_plus(raw_query)
        print(f"[*] Searching for images with query: {raw_query}")

        for page in range(1, max_pages + 1):
            search_url = f"{self.base_url}/search/?q={encoded_query}&type-art=1&order-by=popularity&order-direction=desc&range=all&rating-general=1&page={page}&perpage=48"

            try:
                response = self.scraper.get(search_url, cookies=COOKIES)
                if response.status_code != 200:
                    print(f"[!] Status {response.status_code} on page {page}")
                    continue

                soup = BeautifulSoup(response.text, 'html.parser')
                figures = soup.find_all('figure', id=re.compile(r"sid-\d+"))

                if not figures:
                    break

                for fig in figures:
                    a_tag = fig.find('a', href=True)
                    if a_tag:
                        submission_urls.append(self.base_url + a_tag['href'])

                time.sleep(DELAY)
            except Exception as e:
                print(f"Error: {e}")

        return submission_urls

    def download_image(self, url):
        try:
            response = self.scraper.get(url, cookies=COOKIES)
            soup = BeautifulSoup(response.text, 'html.parser')

            title_tag = soup.find('div', class_='submission-title')
            author_tag = soup.find('a', href=re.compile(r"/user/"))

            if not title_tag:
                print(f"Could not find title for {url}")
                return

            title = title_tag.get_text(strip=True)
            author = author_tag.get_text(strip=True) if author_tag else "Unknown"

            safe_title = re.sub(r'[\\/*?:"<>|]', "", title)[:80]

            download_link = soup.find('a', string=re.compile(r"Download", re.IGNORECASE))

            if not download_link or not download_link.get('href'):
                return

            file_url = download_link['href']
            if file_url.startswith("//"): file_url = "https:" + file_url

            file_ext = os.path.splitext(file_url)[1].lower()

            if file_ext not in IMAGE_EXTENSIONS:
                return

            filename = f"{author} - {safe_title}{file_ext}"
            filepath = os.path.join(OUTPUT_DIR, filename)

            if not os.path.exists(filepath):
                file_response = self.scraper.get(file_url, cookies=COOKIES)

                with open(filepath, "wb") as f:
                    f.write(file_response.content)

        except Exception as e:
            print(f"Failed to process {url}: {e}")

if __name__ == "__main__":
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    tool = FATool()

    user_input = input("Enter image search tags: ")
    if user_input.strip():
        try:
            pages = int(input("Pages (default 1): ") or 1)
        except ValueError:
            pages = 1

        links = tool.search_images(user_input, max_pages=pages)

        if links:
            print(f"Found {len(links)} images. Starting download...")
            for link in links:
                tool.download_image(link)
                time.sleep(DELAY)

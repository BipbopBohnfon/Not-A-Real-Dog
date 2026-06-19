import requests
import os
import time

HEADERS = {
    "User-Agent": "Your Mom Gay/BABABOOIEBOGOSBINTED"
}
BASE_URL = "https://e621.net/posts.json"
DOWNLOAD_FOLDER = "downloaded_images"

ALLOWED_EXTENSIONS = {'jpg', 'jpeg', 'png'}

def download_file(url, folder, file_id, extension):
    filename = f"{file_id}.{extension}"
    path = os.path.join(folder, filename)

    try:
        with requests.get(url, stream=True) as r:
            r.raise_for_status()
            with open(path, 'wb') as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
        return True
    except Exception as e:
        print(f"Failed to download {filename}: {e}")
        return False

def main():
    user_tags = input("Enter search tags: ")

    try:
        max_limit = int(input("Max images to download: "))
    except ValueError:
        max_limit = 50

    if not os.path.exists(DOWNLOAD_FOLDER):
        os.makedirs(DOWNLOAD_FOLDER)

    current_page = 1
    total_downloaded = 0

    while total_downloaded < max_limit:
        params = {
            "tags": user_tags,
            "limit": 320,
            "page": current_page
        }

        try:
            response = requests.get(BASE_URL, headers=HEADERS, params=params)
            response.raise_for_status()

            data = response.json()
            posts = data.get('posts', [])

            if not posts:
                print("No more results found.")
                break

            for post in posts:
                if total_downloaded >= max_limit:
                    break

                file_data = post.get('file')
                if not file_data: continue

                ext = file_data.get('ext')
                if ext not in ALLOWED_EXTENSIONS:
                    continue

                url = file_data.get('url')
                if not url: continue

                p_id = post.get('id')

                success = download_file(url, DOWNLOAD_FOLDER, p_id, ext)
                if success:
                    total_downloaded += 1
                    time.sleep(0.5)

            current_page += 1
            time.sleep(1)

        except requests.exceptions.HTTPError as e:
            print(f"Error: {e}")
            break
        except Exception as e:
            print(f"Error: {e}")
            break

if __name__ == "__main__":
    main()

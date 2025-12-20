import os
from yt_dlp import YoutubeDL

# List of cleaned YouTube URLs (timestamps removed)
video_urls = [
    #"https://www.youtube.com/watch?v=0l6rZ4vfDi0",
    #"https://www.youtube.com/watch?v=aSBFosf8glI",
    #"https://www.youtube.com/watch?v=GSTQJPMZt8A",
    #"https://www.youtube.com/watch?v=Xc8BpP8L2Yo",
    #"https://www.youtube.com/watch?v=3WdDy5_eg9s",
    #"https://www.youtube.com/watch?v=eofbnhUbboo",
    #"https://www.youtube.com/watch?v=qXO6bBrnreA",
    #"https://www.youtube.com/watch?v=qCMnXg36hIo",
    #"https://www.youtube.com/watch?v=YP_TNiS7kHY",
    #"https://www.youtube.com/watch?v=cbWO76FhQBk",
    #"https://www.youtube.com/watch?v=H-_g2rJZ_OA",
    #"https://www.youtube.com/watch?v=TbxEAGHy7yM",
    #"https://www.youtube.com/watch?v=jsT-8bYa6Bk",
    #"https://www.youtube.com/watch?v=ycjZdnOP0uU",
    #"https://www.youtube.com/watch?v=PQUglz_4Whw",
    #"https://www.youtube.com/watch?v=oVSeUTbZNy8",
    #"https://www.youtube.com/watch?v=VVEohwQml0o",
    #"https://www.youtube.com/watch?v=OMYIsyjhl0o",
    "https://www.youtube.com/watch?v=DazpUX6wcSE",
    "https://www.youtube.com/watch?v=AmfvCjJMoXc",
    "https://www.youtube.com/watch?v=D7p0Lv8-J5k",
    "https://www.youtube.com/watch?v=lsQPQsF34S8",
    "https://www.youtube.com/watch?v=QmlUD7jKmqU",
    "https://www.youtube.com/watch?v=b3LevxqNoic",
    "https://www.youtube.com/watch?v=qBsh2NC917E",
    "https://www.youtube.com/watch?v=HF7SHqle6_k",
    "https://www.youtube.com/watch?v=V7oUxH9PVQQ",
    "https://www.youtube.com/watch?v=2VzIZumXNZU",
    "https://www.youtube.com/watch?v=mfFzBykLxW0",
    "https://www.youtube.com/watch?v=V-3ftHkRiqk",
    "https://www.youtube.com/watch?v=p3UGv-Gaol4",
    "https://www.youtube.com/watch?v=aAzghWVNxiw",
    "https://www.youtube.com/watch?v=34MOH3hDP7A",
    "https://www.youtube.com/watch?v=naJeUHu5kJw",
    "https://www.youtube.com/watch?v=3YzRJPSSrNc",
    "https://www.youtube.com/watch?v=Xq6q2dyyBas",
    "https://www.youtube.com/watch?v=aBQqCByWT4c",
    "https://www.youtube.com/watch?v=vM_qtXbZgw8",
    "https://www.youtube.com/watch?v=i9d7k6ijIAI",
    "https://www.youtube.com/watch?v=6sD4vt8ZnkI",
    "https://www.youtube.com/watch?v=FJSV6kbZJhg",
    "https://www.youtube.com/watch?v=sIskP48JCyU",
    "https://www.youtube.com/watch?v=WLQDs97XNWU",
    "https://www.youtube.com/watch?v=eES0aRXhqcI",
    "https://www.youtube.com/watch?v=hdDOjbNzyAs",
    "https://www.youtube.com/watch?v=dUAPisLUiEU",
    "https://www.youtube.com/watch?v=_SQ3M4EcKcQ",
    "https://www.youtube.com/watch?v=I9in6lDGwzA"
]

# Create download folder
output_dir = "./videos_high"
os.makedirs(output_dir, exist_ok=True)

# yt-dlp options (NO cookies)
ydl_opts = {
    'format': 'bestvideo[height<=720]+bestaudio/best',
    'merge_output_format': 'mp4',
    'outtmpl': os.path.join(output_dir, '%(title)s.%(ext)s'),
    'noplaylist': True,
    'quiet': False,
    'progress_hooks': [
        lambda d: print(f"Downloading {d['filename']} - {d['_percent_str']} complete") 
        if d['status'] == 'downloading' else None
    ]
}

# Download all videos
with YoutubeDL(ydl_opts) as ydl:
    ydl.download(video_urls)

print("All public videos downloaded to ./videos_high")
"""Verify the selected sources against the Commons API; refuse restricted licences."""

import re
import time
from datetime import UTC, datetime
from html import unescape
from pathlib import Path
from urllib.parse import urlencode, urlsplit, urlunsplit

from clip_finder.sources import open_url, read_json, verify_license, write_json

SOURCES = [
    ("wozniak", "Interview with Steve Wozniak.webm"),
    ("nasa-earth", "NASA Interview Opportunity- Ready for Takeoff - Trailblazing Satellite Will "
     "Kick Off New Era Of Earth Observations (SVS14844 - Karen St Germain).webm"),
    ("space-architect", "TEDxHouston 2011 - Constance Adams - Space Architect.webm"),
    ("carthage", "Paul Ryan Carthage College Commencement Address 2016.webm"),
    ("climate", "Climate change is simple David Roberts at TEDxTheEvergreenStateCollege.webm"),
    ("free-software", "Free software, free society Richard Stallman at TEDxGeneva 2014.webm"),
    ("happiness", "Happiness is all in your mind Gen Kelsang Nyema at TEDxGreenville 2014.webm"),
    ("cancer-detection", "Jack Andraka - Detecting pancreatic cancer at 15.webm"),
    ("children-divorce", "The impact of divorce on children Tamara D. Afifi at TEDxUCSB.webm"),
    ("music-education", "TEDxSydney - Richard Gill - The Value of Music Education.webm"),
    ("theatre", "What is theatre capable of Simon Stone at TEDxSydney.webm"),
    ("baydoun", ".@fordschool - 2017 Commencement - Bilal Baydoun.webm"),
    ("maher", "Bill Maher @ Berkeley 2014 Winter Commencement.webm"),
    ("marsalis", "Wynton Marsalis' 2013 UVM Commencement Speech.webm"),
    ("daniels", "President Mitch Daniels\u2019 Spring 2021 Commencement Speech.webm"),
    ("kannan", "UC Berkeley Medalist Radhika Kannan Speaks at Commencement.webm"),
    ("carter", "President Jimmy Carter Interview September 2019.webm"),
    ("riley", "Boots Riley- Resistance and Organizing - Part 1 of 2.webm"),
    ("space-crew", "One-Year Crew Talks About Start of -YearInSpace.webm"),
    ("residente", "A Conversation with Residente - Bernie Sanders.webm"),
    ("butty", "VOA'S E2A 60th Anniversary- Reflections from Daybreak Africa Host James Butty.webm"),
]


def main() -> None:
    import json

    target = Path("data/videos.json")
    existing = {v["id"]: v for v in read_json(target)} if target.exists() else {}
    videos = []
    for index, (video_id, title) in enumerate(SOURCES):
        if index:
            time.sleep(2)
        params = {
            "action": "query", "format": "json", "titles": "File:" + title,
            "prop": "videoinfo", "viprop": "url|size|sha1|extmetadata|derivatives",
        }
        api_url = "https://commons.wikimedia.org/w/api.php?" + urlencode(params)
        with open_url(api_url) as response:
            result = json.load(response)
        page = next(iter(result["query"]["pages"].values()))
        info = page["videoinfo"][0]
        metadata = info["extmetadata"]
        licence = metadata["LicenseShortName"]["value"]
        verify_license(licence)
        if not 300 <= info["duration"] <= 1500:
            raise ValueError(f"Duration outside 5-25 minutes: {title}")
        def clean(value: str) -> str:
            return unescape(re.sub(r"<[^>]+>", "", value)).strip()
        author = clean(metadata["Artist"]["value"])
        attribution = clean(metadata.get("Attribution", {}).get("value", author))
        parts = urlsplit(info["url"])
        record = {
            "id": video_id, "title": title,
            "split": "dev" if index < 4 else "test" if index < 11 else "test2",
            "page_url": info["descriptionurl"], "author": author, "licence": licence,
            "licence_url": (metadata.get("LicenseUrl", {}).get("value")
                            or info["descriptionurl"] + "#Licensing"),
            "attribution": attribution, "duration": info["duration"], "sha1": info["sha1"],
            "download_url": urlunsplit((parts.scheme, parts.netloc, parts.path, "", "")),
            "size": info["size"], "extension": ".webm", "commons_page_id": page["pageid"],
            "licence_api_url": api_url, "licence_verified_at": datetime.now(UTC).isoformat(),
        }
        for key in ("download", "speech_review"):
            if key in existing.get(video_id, {}):
                record[key] = existing[video_id][key]
        videos.append(record)
        print(video_id, licence, round(info["duration"]), flush=True)
    if sum(v["size"] for v in videos) >= 4_000_000_000:
        raise ValueError("Dataset exceeds 4 GB")
    write_json(target, videos)


if __name__ == "__main__":
    main()

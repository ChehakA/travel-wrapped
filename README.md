# Travel Wrapped

A Spotify-Wrapped-style video of a year of flights on a glowing 3D globe, plus the flying you do yourself.
Everything comes from one `trips.json` file. Edit it, render, post.

![Final card from the example](docs/card.png)

## Your data stays private

```
cp -r example private
```

Put your own flights in `private/trips.json` and your photos in `private/photos/`. Git ignores the whole
`private/` folder, along with the rendered videos in `out/`. If `private/` doesn't exist, the made-up
trips in `example/` are used.

**Use git or GitHub Desktop, not the "Upload files" button on github.com.** That button ignores `.gitignore`
and would publish anything you drag in.

## Make the video

Needs Python 3.10+, ffmpeg, cairo and gcc (Mac: `brew install ffmpeg cairo` and `xcode-select --install`).

```
pip install -r requirements.txt
python render.py preview   # quick contact sheet: build/preview.png
python render.py card      # final stats card:    out/card.png
python render.py video     # full video:          out/travel_wrapped.mp4
```

The first run downloads the map data. The video is silent, so add music when you post.

**On GitHub:** a push renders the example video, as a check that the code works (Actions tab). It never sees
your private folder, so render your own video on your computer.

## Edit

**Add a flight** (any IATA airport code works):

```json
{"date": "2026-12-24", "from": "RDU", "to": "JFK", "minutes": 98}
```

`minutes` is the flight time. Distance is worked out for you, or set `"miles"` yourself.
Optional: `"skip": true` leaves a flight out but keeps the record, `"date_label": "JUN"` replaces the
on-screen date, and `"note"` is only for you. City names are in `data/airports.json`.

**Add photos:** put them in `private/photos/` (jpg, png or iPhone heic), then list up to three per stop.
The stop plays after the last flight on or before `after`.

```json
{"after": "2026-09-03", "title": "Denver", "caption": "Denver, September", "photos": ["denver1.jpg", "denver2.heic"]}
```

**Add lessons:** `"pilot": {"hours": 12.5, "landings": 34, "aircraft": "C172"}`. Values above are examples; `null` shows "add yours".

**New year:** change `year` and replace the flights. Totals, top route and camera moves update themselves.

Rendering prints a `check:` line whenever you land at one airport and leave from another. Some are normal
(a drive between cities), but it also catches missing or extra flights.

## Files

| File | What it does |
|---|---|
| `private/` | Your flights and photos (never committed) |
| `example/` | Made-up trips to try it with |
| `render.py` | Timeline, camera, text and video export |
| `globe.c` | Draws the globe |
| `setup_map.py` | Downloads the map and builds the globe texture |

Credits: Natural Earth (map), NASA imagery via three-globe, mwgg/Airports (airport list), Anton and Inter fonts (OFL).

Code is under the MIT license.

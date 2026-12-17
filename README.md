# Travel Wrapped

A Spotify-Wrapped-style video of a year of flights and road trips on a 3D globe, plus any flying you do yourself.
Everything comes from one `trips.json` file. Edit it, render, post.

![Final card from the example](docs/card.png)

## Use this template

Click **[Use this template](https://github.com/ChehakA/travel-wrapped/generate)** to get your own copy, then clone it
to your computer and build on it. Keep your real trips in `private/`, as described below, especially if your copy is public.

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

**Add a road trip:** `path` is the route as `[latitude, longitude]` points. Give a point a name to show it
as a stop. A handful of points along the highway is enough. `miles` and `minutes` cover the whole trip.

```json
{"date": "2026-05-17", "title": "Portland", "round_trip": true, "miles": 348, "minutes": 360,
 "path": [["Seattle", 47.61, -122.33], [47.04, -122.90], [46.14, -122.91], ["Portland", 45.52, -122.68]]}
```

**Add photos:** put them in `private/photos/` (jpg, png or iPhone heic), then list up to three per stop.
The stop plays after the last flight on or before `after`.

```json
{"after": "2026-09-03", "title": "Denver", "caption": "Denver, September", "photos": ["denver1.jpg", "denver2.heic"]}
```

**Add lessons:** `"pilot": {"hours": 12.5, "landings": 34, "aircraft": "C172"}`. Values above are examples; `null` shows "add yours".
For a single lesson use `"pilot": {"minutes": 45}`.

**Change the look** with these lines at the top of `trips.json`:

| Setting | Choices |
|---|---|
| `theme` | `daylight`, `midnight`, `sunset`, `lilac`, `aurora`, `rosegold` |
| `font` | `DM Serif Display`, `CaveatTW`, `OutfitTW`, `QuicksandTW`, `PlayfairDisplayTW`, `Anton`, or any font file you add to `fonts/` |
| `dates` | `month` hides exact days; leave it out to show them |

**New year:** change `year` and replace the flights. Totals, top route and camera moves update themselves.

Rendering prints a `check:` line whenever you land at one airport and leave from another. Some are normal
(a drive between cities), but it also catches missing or extra flights.

## Change the code

| To change | Look in |
|---|---|
| Scene order and length | `render.py`, `# ---- timeline` |
| Where the camera goes | `render.py`, `goal()` |
| Colours, or a new theme | `render.py`, `THEMES` (add a line) |
| What's on screen in each scene | `render.py`, `frame()` |
| The stat cards | `render.py`, the `stat(...)` lines in `frame()` |
| The flying lesson | `render.py`, `runway()` |
| How the globe is lit | `globe.c` |
| Map colours | `setup_map.py`, then delete `build/*.npy` |

Run `python render.py preview` after each change. It takes seconds, a full video takes minutes.

Credits: Natural Earth (map), NASA imagery via three-globe, mwgg/Airports (airport list), fonts from Google Fonts (OFL); names ending in TW are fixed-weight copies.

Code is under the MIT license.

# Birdsong HTTP API (v1)

`birdsong run` serves this API on `server.bind` (default `0.0.0.0:8080`). Everything lives under
`/api/v1`, returns JSON unless noted, and needs no authentication: keep the port on your local
network or put a reverse proxy in front of it.

- Timestamps are RFC 3339 in UTC with microsecond precision, for example `2026-05-15T10:00:00.000000Z`.
- `local_date` and `local_hour` use the station time zone (`station.timezone`).
- Errors are JSON with a matching status code: `{"error": "limit must be a positive integer, got \"abc\""}`.
  Bad parameters give `400`, unknown ids, missing files and unknown routes give `404`.
- CORS follows `server.cors_allow_origins` (default `*`). Responses are gzip-compressed when the
  client asks, except audio and the event stream.

Examples use `PI=http://birdsong.local:8080`.

## Ingesting detections

Two ways to receive every detection exactly once, with the time it happened.

**Poll with a cursor.** Detection ids are assigned in the order detections are stored and are
never reused, so the highest id you have processed is a complete cursor.

```bash
PI=http://birdsong.local:8080
cursor=0   # persist this between runs
while true; do
  page=$(curl -s "$PI/api/v1/detections?after_id=$cursor&order=asc&limit=500")
  echo "$page" | jq -c '.items[] | {id, detected_at, common_name, confidence}'
  next=$(echo "$page" | jq '.next_after_id')
  [ "$next" != "null" ] && cursor=$next
  sleep 30
done
```

**Push with Server-Sent Events.** Keep one connection open. Send the last id you processed as
`Last-Event-ID` when you reconnect and anything stored in between is replayed first.

```bash
curl -N "$PI/api/v1/stream"
curl -N -H "Last-Event-ID: 1234" "$PI/api/v1/stream"
```

Browsers do this automatically: `new EventSource("/api/v1/stream")` reconnects with the last id.

## Detection object

Returned by the detection endpoints and as the `data` of stream events.

```json
{
  "id": 1234,
  "detected_at": "2026-05-15T10:00:00.000000Z",
  "local_date": "2026-05-15",
  "local_hour": 6,
  "week": 19,
  "scientific_name": "Poecile atricapillus",
  "common_name": "Black-capped Chickadee",
  "confidence": 0.752,
  "source_id": "mic0",
  "model_id": "birdnet-v2.4",
  "kind": "animal",
  "clip_path": "2026-05-15/Black_capped_Chickadee/2026-05-15T10-00-00.000Z_mic0_0.75.flac",
  "clip_bytes": 413702,
  "spectrogram_path": "2026-05-15/Black_capped_Chickadee/2026-05-15T10-00-00.000Z_mic0_0.75.png"
}
```

`kind` is `animal` (a species, or an animal sound such as a dog's bark) or `sound_event` (engines,
sirens, rain, music and other non-animal sounds). `model_id` is `birdnet-v2.4` or `perch-v2`. `detected_at` is the start of the analysis window,
which is 3 s long for BirdNET and 5 s for Perch.

`detected_at` is the start of the 3-second analysis window. `clip_bytes` is the disk space used by
the clip's audio and spectrogram together, which is what `retention.clip_max_total_mb` counts.
`clip_path` and `spectrogram_path` become `null` when the retention window deletes the files; the
detection itself is kept. A clip is
attached a moment after the detection is stored, so a brand-new detection can briefly have
`clip_path: null`.

## Endpoints

### `GET /api/v1/health`

Liveness and pipeline counters. Always `200` while the process runs.

```bash
curl -s "$PI/api/v1/health"
```

```json
{
  "status": "ok",
  "version": "0.2.1",
  "uptime_s": 3600,
  "station": "Backyard",
  "model_id": "birdnet-v2.4",
  "last_chunk_at": "2026-05-15T10:59:57.000000Z",
  "seconds_since_last_chunk": 3.1,
  "stats": {
    "chunks_processed": 1200, "chunks_dropped": 0, "masked_chunks": 4,
    "privacy_person": {
      "by_confidence": [{"up_to": 0.001, "chunks": 0}, {"up_to": 0.01, "chunks": 0},
                        {"up_to": 0.05, "chunks": 0}, {"up_to": 0.1, "chunks": 0},
                        {"up_to": 0.25, "chunks": 0}, {"up_to": 0.5, "chunks": 0},
                        {"up_to": 1.0, "chunks": 2}],
      "by_class": {"Human vocal_Human vocal": 2}
    },
    "gaps": 0,
    "clock_reanchors": 0, "clock_samples_inserted": 24192, "clock_samples_dropped": 0,
    "clock_correction_ppm": 140.0,
    "detections": 57, "unconfirmed_detections": 0, "inference_errors": 0, "store_errors": 0,
    "clips_written": 41, "clip_errors": 0, "mean_inference_ms": 312.5,
    "last_chunk_at": "2026-05-15T10:59:57.000000Z",
    "last_processed_at": "2026-05-15T11:00:00.300000Z"
  }
}
```

`last_chunk_at` is the audio time of the newest analysed chunk; `seconds_since_last_chunk` is
measured from when it was processed (wall clock). A growing `seconds_since_last_chunk` means audio stopped arriving; a growing `chunks_dropped`
means the computer cannot keep up with inference. `unconfirmed_detections` counts detections
dropped because their species never repeated inside `detection.confirmation_window_seconds`; it
stays `0` unless `detection.min_detections` is raised above `1`.

`masked_chunks` counts windows blanked by the privacy filter: a window where a person class
passed the rule, and the windows either side of it. `privacy_person` counts the windows where a
person class ranked within the privacy cutoff (`detection.privacy_threshold`), by that class's
confidence (above the previous bucket's `up_to`, at most its own) and by class name, whether or
not they were masked. It shows how many windows a given `detection.privacy_min_confidence` would
still mask.

The `clock_*` fields describe the microphone's clock. A capture clock rarely runs at exactly
48 kHz; Birdsong keeps its timeline in step with the computer's clock by repeating or skipping
single samples (`clock_samples_inserted` / `clock_samples_dropped`, at most 1 in 1 000), and
`clock_correction_ppm` is the net rate (positive: the microphone runs slow; 140 ppm, 2 s every
4 hours, is typical for a USB microphone). `clock_reanchors` counts the times the timestamps
jumped to the wall clock instead: a stalled or restarted source, or drift faster than the
correction can follow. Each re-anchor also counts in `gaps`, which counts every discontinuity in
the audio timeline; `gaps` minus `clock_reanchors` is audio that went missing.

### `GET /api/v1/privacy`

What the privacy filter saw in the newest chunks (up to 720, an hour of 5 s windows; oldest
first), for checking that it masks people and nothing else. Only class names and scores are kept,
never audio, and the log is lost on restart.

```json
{
  "privacy_filter": true,
  "privacy_classes": "all",
  "rank_cutoff": 10,
  "privacy_min_confidence": 0.0,
  "recent": [
    {
      "at": "2026-05-15T10:59:57.000000Z",
      "source_id": "mic0",
      "person": {"class": "Walk_and_footsteps", "rank": 7, "confidence": 0.012},
      "voice": {"class": "Speech", "rank": 412, "confidence": 0.00004},
      "person_present": true
    }
  ]
}
```

`person` is the best-ranked person class of any kind and `voice` the best-ranked voice class
(rank 1 is the chunk's top class). `person_present` is the filter's verdict for that chunk: the
class counted by `detection.privacy_classes` ranked within `rank_cutoff` and scored at least
`privacy_min_confidence`. A chunk with `person_present` is masked together with the chunk before
and after it.

### `GET /api/v1/detections`

Detections matching every given filter.

| Parameter | Meaning |
|-----------|---------|
| `after_id` | Only ids greater than this. The cursor for ingestion. |
| `before_id` | Only ids less than this. For paging back in time. |
| `since` | `detected_at` at or after this RFC 3339 time. |
| `until` | `detected_at` before this RFC 3339 time. |
| `species` | Exact scientific name, for example `Cardinalis cardinalis`. |
| `min_confidence` | `0` to `1`. |
| `kind` | `animal`, `sound_event` or `all` (default): both kinds, so ingestion sees everything. |
| `limit` | Page size, default `100`. Values above `1000` are treated as `1000`. |
| `order` | `desc` (newest first, default) or `asc`. |

```bash
curl -s "$PI/api/v1/detections?species=Cardinalis%20cardinalis&min_confidence=0.8&limit=10"
curl -s "$PI/api/v1/detections?since=2026-05-15T00:00:00Z&until=2026-05-16T00:00:00Z&order=asc"
```

```json
{ "items": [ { "id": 1234, "...": "..." } ], "next_after_id": 1234, "next_before_id": null }
```

- `next_after_id` is the highest id on the page, or `null` for an empty page. Use it as `after_id`.
- `next_before_id` is the lowest id when the page is full, otherwise `null`. Use it as `before_id`
  to fetch the previous page of a newest-first listing.

### `GET /api/v1/detections/latest`

The newest detections. `limit` defaults to `20`. Same response shape as above.

```bash
curl -s "$PI/api/v1/detections/latest?limit=5"
```

### `GET /api/v1/detections/{id}`

One detection. `404` if the id does not exist.

```bash
curl -s "$PI/api/v1/detections/1234"
```

### `GET /api/v1/detections/{id}/audio`

The saved clip as `audio/flac` (default) or `audio/wav`, following `storage.clip_format`: mono, 48 kHz, 16-bit, 6 s by default. Supports `Range` requests so
`<audio>` elements can seek. `404` when the clip was never saved or has been purged.

```bash
curl -s -o clip.flac "$PI/api/v1/detections/1234/audio"
curl -s -H "Range: bytes=0-99" -o head.bin "$PI/api/v1/detections/1234/audio"
```

```html
<audio controls src="http://birdsong.local:8080/api/v1/detections/1234/audio"></audio>
```

### `GET /api/v1/detections/{id}/spectrogram.png`

An 800 × 300 indexed-colour PNG spectrogram (0 to 12 kHz) of the clip. `404` when absent.

```bash
curl -s -o spec.png "$PI/api/v1/detections/1234/spectrogram.png"
```

### `PUT /api/v1/detections/{id}/review`

Record whether a detection was right: `{"verdict": "correct"}`, `{"verdict": "wrong"}`, or
`{"verdict": null}` to clear it. Returns the detection, whose `review` field is then `"correct"`,
`"wrong"` or `null`. `404` for an unknown id, `400` for any other verdict. The dashboard's ✓ / ✗
buttons use this. Browsers on other sites cannot call it: CORS allows them only GET, HEAD and
OPTIONS.

```bash
curl -s -X PUT -H 'Content-Type: application/json' -d '{"verdict":"wrong"}' "$PI/api/v1/detections/1234/review"
```

### `GET /api/v1/reviews`

Per species: how many detections were reviewed, how many were correct, `precision`, and
`suggested_min_confidence`: the lowest confidence at which the reviewed detections of that species
are at least 90 % correct (over at least 5 of them), when some were wrong. Put it in
`detection.species_min_confidence` to apply it. `null` when every review was correct or there are
not yet enough.

```json
{
  "target_precision": 0.9,
  "min_reviews": 5,
  "items": [
    { "scientific_name": "Vireo olivaceus", "common_name": "Red-eyed Vireo", "reviewed": 12,
      "correct": 8, "wrong": 4, "precision": 0.667, "suggested_min_confidence": 0.71 }
  ]
}
```

### `GET /api/v1/reviews/queue`

Detections worth checking by ear, as in the dashboard's "Check these" list: one per animal species
that has at most `rare_max_detections` (10) detections ever, or was first recorded within
`new_within_days` (7), and has no detection reviewed as correct. Each is the species' most confident
unreviewed detection that still has a recording; species heard most recently come first. Marking
it correct takes the species out of the queue; marking it wrong brings up the species' next
recording, if there is one. `reason` is `new` or `rare`. `total` counts the whole queue, `items`
holds the first `limit` of it (default 10).

```bash
curl -s "$PI/api/v1/reviews/queue?limit=3"
```

```json
{
  "rare_max_detections": 10,
  "new_within_days": 7,
  "total": 27,
  "items": [
    { "reason": "rare", "species_total": 8, "species_first_seen": "2026-09-19T05:12:40.000000Z",
      "species_last_seen": "2026-12-21T09:31:05.000000Z",
      "info_url": "https://www.allaboutbirds.org/guide/Boreal_Owl/overview",
      "detection": { "id": 46682, "common_name": "Boreal Owl", "confidence": 0.82, "...": "..." } }
  ]
}
```

### `GET /api/v1/species`

One entry per species, most detections first. Optional `since` (RFC 3339); all time without it.
`kind` is `animal` by default, like the dashboard's charts; use `sound_event` for the non-animal
sounds, or `all`. Each item has `info_url`: where to read about the species (Cornell Lab's All
About Birds for birds, iNaturalist for other animals), or `null` for sound events and species
without a known page; `/stats/daily` and `/stats/recent` items carry it too. `/stats/daily` and `/stats/recent` take the same `kind` parameter and default.

```bash
curl -s "$PI/api/v1/species?since=2026-05-01T00:00:00Z"
```

```json
{
  "since": "2026-05-01T00:00:00Z",
  "items": [
    {
      "scientific_name": "Poecile atricapillus",
      "common_name": "Black-capped Chickadee",
      "count": 42,
      "first_seen": "2026-05-01T09:12:03.000000Z",
      "last_seen": "2026-05-15T10:00:00.000000Z",
      "max_confidence": 0.93,
      "best_detection_id": 1102,
      "best_clip_detection_id": 1102
    }
  ]
}
```

`best_clip_detection_id` is the highest-confidence detection that still has audio, or `null`.

### `GET /api/v1/stats/daily`

Detections per species per local hour for one day: the data for a "today by hour" chart.
`date` is `YYYY-MM-DD` in the station time zone and defaults to today.

```bash
curl -s "$PI/api/v1/stats/daily?date=2026-05-15"
```

```json
{
  "date": "2026-05-15",
  "species": [
    {
      "scientific_name": "Poecile atricapillus",
      "common_name": "Black-capped Chickadee",
      "total": 12,
      "by_hour": [0,0,0,0,0,2,5,3,1,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0]
    }
  ]
}
```

`by_hour[0]` is midnight to 1 a.m. local time. Species are sorted by `total`, most first.

### `GET /api/v1/stats/recent`

Per-species counts for a recent window: the data for a "latest birds" bar chart. `window` is one
of `1h`, `6h`, `24h` (default), `7d`, `30d`.

```bash
curl -s "$PI/api/v1/stats/recent?window=6h"
```

```json
{
  "window": "6h",
  "since": "2026-05-15T05:00:00Z",
  "until": "2026-05-15T11:00:00Z",
  "species": [ { "common_name": "Black-capped Chickadee", "count": 9, "...": "same fields as /species" } ]
}
```

### `GET /api/v1/stream`

Server-Sent Events (`text/event-stream`). Each stored detection produces:

```text
event: detection
id: 1234
data: {"id":1234,"detected_at":"2026-05-15T10:00:00.000000Z", ...}
```

- With a `Last-Event-ID` header, detections with larger ids are replayed from the database before
  live events. Ids are never sent twice on one connection.
- Comment lines (`:`) are sent periodically to keep proxies from closing idle connections.
- The stream closes when the server shuts down; clients should reconnect with `Last-Event-ID`.

```bash
curl -N "$PI/api/v1/stream"
```

### `GET /metrics`

Prometheus text format (outside `/api/v1`, where scrapers expect it). Counters reset when the
process restarts; `birdsong_species_detections` comes from the database and does not.

```bash
curl -s "http://birdsong.local:8080/metrics"
```

```text
# TYPE birdsong_chunks_processed_total counter
birdsong_chunks_processed_total 1200
birdsong_chunks_dropped_total 0
birdsong_inference_seconds 0.312
birdsong_seconds_since_last_chunk 1.4
birdsong_clip_bytes 25318044
birdsong_species_detections{scientific_name="Poecile atricapillus",common_name="Black-capped Chickadee",kind="animal"} 42
birdsong_build_info{version="0.2.1",model="birdnet-v2.4",station="Backyard"} 1
```

`birdsong_species_detections` has a `kind` label (`animal` or `sound_event`).

Also exported: `birdsong_uptime_seconds`, `birdsong_masked_chunks_total`,
`birdsong_privacy_person_chunks_total{max_confidence}` and
`birdsong_privacy_person_class_chunks_total{class}` (the two halves of `privacy_person` above),
`birdsong_audio_gaps_total`, `birdsong_detections_total`, `birdsong_inference_errors_total`,
`birdsong_store_errors_total`, `birdsong_clips_written_total`, `birdsong_clip_errors_total`,
`birdsong_unconfirmed_detections_total`, `birdsong_clock_reanchors_total`,
`birdsong_clock_samples_inserted_total`, `birdsong_clock_samples_dropped_total`,
`birdsong_clock_correction_ppm`.

### `GET /api/v1/config`

The effective configuration, with credentials in stream URLs replaced by `***`.

```bash
curl -s "$PI/api/v1/config" | jq .detection
```

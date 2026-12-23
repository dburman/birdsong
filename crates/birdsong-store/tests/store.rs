//! SqliteStore against a real database file in a temp directory.
#![forbid(unsafe_code)]

use std::collections::HashSet;
use std::sync::Arc;

use birdsong_core::config::RetentionConfig;
use birdsong_core::{Detection, DetectionKind};
use birdsong_store::{
    AnalysisParams, ClipInfo, DetectionQuery, DetectionStore, Order, PurgeReason, SqliteStore,
    StoreOptions,
};
use chrono::{DateTime, NaiveDate, TimeDelta, TimeZone, Utc};

fn opts() -> StoreOptions {
    StoreOptions {
        timezone: chrono_tz::America::New_York,
        params: AnalysisParams {
            latitude: Some(42.36),
            longitude: Some(-71.06),
            sensitivity: 1.25,
            overlap_seconds: 0.0,
            min_confidence: 0.7,
        },
    }
}

async fn open() -> (tempfile::TempDir, SqliteStore) {
    let dir = tempfile::tempdir().unwrap();
    let store = SqliteStore::open(&dir.path().join("sub/birdsong.sqlite"), opts())
        .await
        .unwrap();
    (dir, store)
}

fn utc(y: i32, mo: u32, d: u32, h: u32, mi: u32) -> DateTime<Utc> {
    Utc.with_ymd_and_hms(y, mo, d, h, mi, 0).unwrap()
}

fn det(sci: &str, common: &str, conf: f32, at: DateTime<Utc>) -> Detection {
    Detection {
        id: None,
        detected_at: at,
        scientific_name: sci.into(),
        common_name: common.into(),
        confidence: conf,
        source_id: "mic0".into(),
        model_id: "birdnet-v2.4".into(),
        kind: birdsong_core::DetectionKind::Animal,
        clip_path: None,
    }
}

fn clip(path: &str, bytes: u64) -> ClipInfo {
    ClipInfo {
        clip_path: path.into(),
        clip_bytes: bytes,
        spectrogram_path: Some(format!("{path}.png")),
    }
}

#[tokio::test]
async fn insert_get_round_trip() {
    let (_dir, store) = open().await;
    // 2026-05-15 10:00:03.123456789 UTC = 06:00 EDT; nanoseconds are truncated to micros.
    let at = utc(2026, 5, 15, 10, 0) + TimeDelta::nanoseconds(3_123_456_789);
    let id = store
        .insert(&det(
            "Poecile atricapillus",
            "Black-capped Chickadee",
            0.87,
            at,
        ))
        .await
        .unwrap();
    let r = store.get(id).await.unwrap().expect("stored");
    assert_eq!(r.id, id);
    assert_eq!(
        r.detected_at,
        utc(2026, 5, 15, 10, 0) + TimeDelta::microseconds(3_123_456)
    );
    assert_eq!(r.local_date, NaiveDate::from_ymd_opt(2026, 5, 15).unwrap());
    assert_eq!(r.local_hour, 6);
    assert_eq!(r.week, Some(19)); // May (5) → (5-1)*4 + week 3 of the month
    assert_eq!(r.common_name, "Black-capped Chickadee");
    assert!((r.confidence - 0.87).abs() < 1e-6);
    assert_eq!(r.clip_path, None);
    assert_eq!(r.to_detection().id, Some(id));
    assert!(store.get(id + 1000).await.unwrap().is_none());

    store
        .set_clip(
            &[id],
            Some(&clip("2026-05-15/Black_capped_Chickadee/a.wav", 576_044)),
        )
        .await
        .unwrap();
    let r = store.get(id).await.unwrap().unwrap();
    assert_eq!(
        r.clip_path.as_deref(),
        Some("2026-05-15/Black_capped_Chickadee/a.wav")
    );
    assert_eq!(r.clip_bytes, Some(576_044));
    assert_eq!(
        r.spectrogram_path.as_deref(),
        Some("2026-05-15/Black_capped_Chickadee/a.wav.png")
    );
    store.set_clip(&[id], None).await.unwrap();
    assert_eq!(store.get(id).await.unwrap().unwrap().clip_path, None);
}

#[tokio::test]
async fn insert_many_is_ordered_and_reopen_keeps_data() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("birdsong.sqlite");
    let store = SqliteStore::open(&path, opts()).await.unwrap();
    let at = utc(2026, 6, 1, 12, 0);
    let ids = store
        .insert_many(&[
            det("A a", "a", 0.9, at),
            det("B b", "b", 0.8, at),
            det("C c", "c", 0.75, at),
        ])
        .await
        .unwrap();
    assert_eq!(ids.len(), 3);
    assert!(ids[0] < ids[1] && ids[1] < ids[2]);
    store.close().await;

    let store = SqliteStore::open(&path, opts()).await.unwrap(); // migrations already applied
    let all = store
        .list(&DetectionQuery {
            order: Order::Asc,
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(all.iter().map(|r| r.id).collect::<Vec<_>>(), ids);
}

#[tokio::test]
async fn list_filters() {
    let (_dir, store) = open().await;
    let t0 = utc(2026, 6, 1, 12, 0);
    for i in 0..10 {
        let (sci, common) = if i % 2 == 0 {
            ("A a", "a")
        } else {
            ("B b", "b")
        };
        store
            .insert(&det(
                sci,
                common,
                0.7 + i as f32 * 0.02,
                t0 + TimeDelta::minutes(i),
            ))
            .await
            .unwrap();
    }
    let ids = |v: &[birdsong_store::DetectionRecord]| v.iter().map(|r| r.id).collect::<Vec<_>>();

    let desc = store.list(&DetectionQuery::default()).await.unwrap();
    assert_eq!(
        ids(&desc),
        (1..=10).rev().collect::<Vec<_>>(),
        "default: newest first"
    );

    let q = DetectionQuery {
        species: Some("A a".into()),
        order: Order::Asc,
        ..Default::default()
    };
    assert_eq!(ids(&store.list(&q).await.unwrap()), [1, 3, 5, 7, 9]);

    let q = DetectionQuery {
        since: Some(t0 + TimeDelta::minutes(3)),
        until: Some(t0 + TimeDelta::minutes(6)),
        order: Order::Asc,
        ..Default::default()
    };
    assert_eq!(
        ids(&store.list(&q).await.unwrap()),
        [4, 5, 6],
        "since inclusive, until exclusive"
    );

    let q = DetectionQuery {
        min_confidence: Some(0.85),
        order: Order::Asc,
        ..Default::default()
    };
    assert_eq!(ids(&store.list(&q).await.unwrap()), [9, 10]);

    let q = DetectionQuery {
        after_id: Some(7),
        order: Order::Asc,
        limit: Some(2),
        ..Default::default()
    };
    assert_eq!(ids(&store.list(&q).await.unwrap()), [8, 9]);

    let q = DetectionQuery {
        before_id: Some(4),
        ..Default::default()
    };
    assert_eq!(ids(&store.list(&q).await.unwrap()), [3, 2, 1]);

    let q = DetectionQuery {
        limit: Some(0),
        ..Default::default()
    };
    assert_eq!(
        store.list(&q).await.unwrap().len(),
        1,
        "limit clamped to at least 1"
    );
    assert_eq!(
        DetectionQuery {
            limit: Some(50_000),
            ..Default::default()
        }
        .effective_limit(),
        1000
    );
}

#[tokio::test]
async fn cursor_pagination_is_stable_under_concurrent_inserts() {
    let (_dir, store) = open().await;
    let store = Arc::new(store);
    const TOTAL: usize = 300;

    let writer = {
        let store = Arc::clone(&store);
        tokio::spawn(async move {
            let t0 = utc(2026, 6, 1, 12, 0);
            for i in 0..TOTAL / 3 {
                let at = t0 + TimeDelta::seconds(3 * i as i64);
                store
                    .insert_many(&[
                        det("A a", "a", 0.9, at),
                        det("B b", "b", 0.8, at),
                        det("C c", "c", 0.7, at),
                    ])
                    .await
                    .unwrap();
                tokio::task::yield_now().await;
            }
        })
    };

    let mut seen: Vec<i64> = Vec::new();
    let mut cursor = 0;
    loop {
        let writer_done = writer.is_finished();
        let page = store
            .list(&DetectionQuery {
                after_id: Some(cursor),
                order: Order::Asc,
                limit: Some(17),
                ..Default::default()
            })
            .await
            .unwrap();
        if page.is_empty() {
            if writer_done {
                break;
            }
            tokio::task::yield_now().await;
            continue;
        }
        for r in &page {
            assert!(
                r.id > cursor,
                "ids must strictly increase: {} after {cursor}",
                r.id
            );
            cursor = r.id;
            seen.push(r.id);
        }
    }
    writer.await.unwrap();
    assert_eq!(seen.len(), TOTAL, "every row delivered exactly once");
    assert_eq!(seen.iter().collect::<HashSet<_>>().len(), TOTAL);
}

#[tokio::test]
async fn daily_stats_across_dst_changes() {
    let (_dir, store) = open().await;
    // America/New_York springs forward 2026-03-08 02:00 EST → 03:00 EDT.
    store
        .insert(&det("A a", "Alpha", 0.9, utc(2026, 3, 8, 4, 30)))
        .await
        .unwrap(); // 03-07 23:30 EST
    store
        .insert(&det("A a", "Alpha", 0.9, utc(2026, 3, 8, 6, 30)))
        .await
        .unwrap(); // 01:30 EST
    store
        .insert(&det("A a", "Alpha", 0.9, utc(2026, 3, 8, 7, 30)))
        .await
        .unwrap(); // 03:30 EDT
    store
        .insert(&det("B b", "Beta", 0.9, utc(2026, 3, 8, 7, 45)))
        .await
        .unwrap(); // 03:45 EDT
                   // Falls back 2026-11-01 02:00 EDT → 01:00 EST: 01:30 happens twice.
    store
        .insert(&det("C c", "Gamma", 0.9, utc(2026, 11, 1, 5, 30)))
        .await
        .unwrap(); // 01:30 EDT
    store
        .insert(&det("C c", "Gamma", 0.9, utc(2026, 11, 1, 6, 30)))
        .await
        .unwrap(); // 01:30 EST

    let spring = store
        .stats_daily(NaiveDate::from_ymd_opt(2026, 3, 8).unwrap(), None)
        .await
        .unwrap();
    assert_eq!(spring.species.len(), 2);
    assert_eq!(spring.species[0].common_name, "Alpha");
    assert_eq!(spring.species[0].total, 2);
    assert_eq!(spring.species[0].by_hour[1], 1);
    assert_eq!(
        spring.species[0].by_hour[2], 0,
        "02:00-03:00 does not exist that day"
    );
    assert_eq!(spring.species[0].by_hour[3], 1);
    assert_eq!(spring.species[1].common_name, "Beta");
    assert_eq!(spring.species[1].by_hour[3], 1);

    let eve = store
        .stats_daily(NaiveDate::from_ymd_opt(2026, 3, 7).unwrap(), None)
        .await
        .unwrap();
    assert_eq!(eve.species.len(), 1);
    assert_eq!(
        eve.species[0].by_hour[23], 1,
        "04:30 UTC belongs to the previous local day"
    );

    let fall = store
        .stats_daily(NaiveDate::from_ymd_opt(2026, 11, 1).unwrap(), None)
        .await
        .unwrap();
    assert_eq!(fall.species[0].total, 2);
    assert_eq!(fall.species[0].by_hour[1], 2, "both 01:30s land in hour 1");

    let empty = store
        .stats_daily(NaiveDate::from_ymd_opt(2026, 1, 1).unwrap(), None)
        .await
        .unwrap();
    assert!(empty.species.is_empty());
}

#[tokio::test]
async fn species_summary_aggregates() {
    let (_dir, store) = open().await;
    let t0 = utc(2026, 6, 1, 12, 0);
    let a1 = store.insert(&det("A a", "Alpha", 0.80, t0)).await.unwrap();
    let a2 = store
        .insert(&det("A a", "Alpha", 0.95, t0 + TimeDelta::minutes(1)))
        .await
        .unwrap();
    let a3 = store
        .insert(&det("A a", "Alpha", 0.90, t0 + TimeDelta::minutes(2)))
        .await
        .unwrap();
    let b1 = store
        .insert(&det("B b", "Beta", 0.75, t0 + TimeDelta::minutes(3)))
        .await
        .unwrap();
    store
        .set_clip(&[a1], Some(&clip("a1.wav", 10)))
        .await
        .unwrap();
    store
        .set_clip(&[a3], Some(&clip("a3.wav", 10)))
        .await
        .unwrap();

    let all = store.species_summary(None, None).await.unwrap();
    assert_eq!(all.len(), 2);
    let a = &all[0];
    assert_eq!(
        (a.scientific_name.as_str(), a.common_name.as_str(), a.count),
        ("A a", "Alpha", 3)
    );
    assert_eq!(a.first_seen, t0);
    assert_eq!(a.last_seen, t0 + TimeDelta::minutes(2));
    assert!((a.max_confidence - 0.95).abs() < 1e-6);
    assert_eq!(a.best_detection_id, a2);
    assert_eq!(
        a.best_clip_detection_id,
        Some(a3),
        "best among those with clips"
    );
    assert_eq!(all[1].best_detection_id, b1);
    assert_eq!(all[1].best_clip_detection_id, None);

    let recent = store
        .species_summary(Some(t0 + TimeDelta::minutes(2)), None)
        .await
        .unwrap();
    assert_eq!(
        recent
            .iter()
            .map(|s| (s.common_name.as_str(), s.count))
            .collect::<Vec<_>>(),
        [("Alpha", 1), ("Beta", 1)]
    );
}

/// The summary against a direct computation, on data with tied confidences, renamed species, clips
/// on some detections and both kinds.
#[tokio::test]
async fn species_summary_matches_a_direct_computation() {
    let (_dir, store) = open().await;
    let t0 = utc(2026, 6, 1, 0, 0);
    // A small linear congruential generator: deterministic, no dependency.
    let mut seed: u64 = 0x5eed;
    let mut next = |n: u64| {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 33) % n
    };
    let mut rows = Vec::new();
    for i in 0..600 {
        let s = next(7);
        let mut d = det(
            &format!("S{s} x"),
            &format!("Name {s} v{}", next(2)),
            [0.5, 0.6, 0.7, 0.8, 0.9][next(5) as usize],
            t0 + TimeDelta::minutes(i),
        );
        if s == 6 {
            d.kind = DetectionKind::SoundEvent;
        }
        let id = store.insert(&d).await.unwrap();
        let clipped = next(3) == 0;
        if clipped {
            store
                .set_clip(&[id], Some(&clip(&format!("c{id}.flac"), 1)))
                .await
                .unwrap();
        }
        rows.push((id, d, clipped));
    }

    for (since, kind) in [
        (None, None),
        (None, Some(DetectionKind::Animal)),
        (Some(t0 + TimeDelta::minutes(400)), None),
        (
            Some(t0 + TimeDelta::minutes(590)),
            Some(DetectionKind::SoundEvent),
        ),
    ] {
        let got = store.species_summary(since, kind).await.unwrap();
        let rows: Vec<_> = rows
            .iter()
            .filter(|(_, d, _)| since.is_none_or(|t| d.detected_at >= t))
            .filter(|(_, d, _)| kind.is_none_or(|k| d.kind == k))
            .collect();
        let mut names: Vec<&str> = rows
            .iter()
            .map(|(_, d, _)| d.scientific_name.as_str())
            .collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(got.len(), names.len(), "{since:?} {kind:?}");
        for s in &got {
            let of: Vec<_> = rows
                .iter()
                .filter(|(_, d, _)| d.scientific_name == s.scientific_name)
                .collect();
            // Confidences are positive, so their bit patterns sort like the values.
            let best = of
                .iter()
                .max_by_key(|r| (r.1.confidence.to_bits(), r.0))
                .unwrap();
            let best_clip = of
                .iter()
                .filter(|r| r.2)
                .max_by_key(|r| (r.1.confidence.to_bits(), r.0))
                .map(|r| r.0);
            assert_eq!(s.count, of.len() as u64);
            assert_eq!(s.best_detection_id, best.0);
            assert_eq!(s.common_name, best.1.common_name);
            assert_eq!(s.best_clip_detection_id, best_clip);
            assert_eq!(
                s.first_seen,
                of.iter().map(|r| r.1.detected_at).min().unwrap()
            );
            assert_eq!(
                s.last_seen,
                of.iter().map(|r| r.1.detected_at).max().unwrap()
            );
            assert_eq!(s.max_confidence, best.1.confidence);
        }
        let counts: Vec<u64> = got.iter().map(|s| s.count).collect();
        assert!(
            counts.windows(2).all(|w| w[0] >= w[1]),
            "most detections first"
        );
    }
}

#[tokio::test]
async fn sound_events_are_stored_and_filtered_by_kind() {
    let (_dir, store) = open().await;
    let t0 = utc(2026, 6, 1, 12, 0);
    store.insert(&det("A a", "Alpha", 0.8, t0)).await.unwrap();
    let engine = store
        .insert(&Detection {
            kind: DetectionKind::SoundEvent,
            ..det("Engine", "Engine", 0.99, t0 + TimeDelta::minutes(1))
        })
        .await
        .unwrap();
    assert_eq!(
        store.get(engine).await.unwrap().unwrap().kind,
        DetectionKind::SoundEvent
    );

    let summary = |kind| {
        let store = store.clone();
        async move { store.species_summary(None, kind).await.unwrap() }
    };
    let events = summary(Some(DetectionKind::SoundEvent)).await;
    assert_eq!(events.len(), 1);
    assert_eq!(
        (events[0].best_detection_id, events[0].kind),
        (engine, DetectionKind::SoundEvent)
    );
    let animals = summary(Some(DetectionKind::Animal)).await;
    assert_eq!(animals.len(), 1);
    assert_eq!(animals[0].kind, DetectionKind::Animal);
    assert_eq!(summary(None).await.len(), 2, "no filter: both kinds");

    let listed = store
        .list(&DetectionQuery {
            kind: Some(DetectionKind::SoundEvent),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(listed.iter().map(|r| r.id).collect::<Vec<_>>(), [engine]);

    let day = t0.with_timezone(&chrono_tz::America::New_York).date_naive();
    let daily = store
        .stats_daily(day, Some(DetectionKind::Animal))
        .await
        .unwrap();
    assert_eq!(daily.species.len(), 1);
    assert_eq!(daily.species[0].scientific_name, "A a");
    assert_eq!(store.stats_daily(day, None).await.unwrap().species.len(), 2);
}

#[tokio::test]
async fn reviews_are_stored_and_summarised() {
    use birdsong_store::Review;
    let (_dir, store) = open().await;
    let t0 = utc(2026, 6, 1, 12, 0);
    let mut ids = Vec::new();
    for (i, conf) in [0.51, 0.53, 0.55, 0.58, 0.61, 0.66, 0.7, 0.8, 0.9]
        .iter()
        .enumerate()
    {
        ids.push(
            store
                .insert(&det(
                    "A a",
                    "Alpha",
                    *conf,
                    t0 + TimeDelta::minutes(i as i64),
                ))
                .await
                .unwrap(),
        );
    }
    for (id, review) in ids.iter().zip([
        Review::Wrong,
        Review::Wrong,
        Review::Correct,
        Review::Wrong,
        Review::Correct,
        Review::Correct,
        Review::Correct,
        Review::Correct,
        Review::Correct,
    ]) {
        assert!(store.set_review(*id, Some(review)).await.unwrap());
    }
    assert!(!store
        .set_review(999_999, Some(Review::Correct))
        .await
        .unwrap());
    assert_eq!(
        store.get(ids[0]).await.unwrap().unwrap().review,
        Some(Review::Wrong)
    );

    let summary = store.review_summary().await.unwrap();
    assert_eq!(summary.len(), 1);
    let a = &summary[0];
    assert_eq!((a.reviewed, a.correct, a.wrong), (9, 6, 3));
    assert_eq!(a.precision, 0.667);
    assert_eq!(a.suggested_min_confidence, Some(0.61));

    // Clearing a review removes it from the summary.
    for id in &ids {
        store.set_review(*id, None).await.unwrap();
    }
    assert!(store.review_summary().await.unwrap().is_empty());
    assert_eq!(store.get(ids[0]).await.unwrap().unwrap().review, None);
}

/// Rows stored before the `kind` column existed get the right kind from the migration.
#[tokio::test]
async fn kind_migration_backfills_existing_rows() {
    let pool = sqlx::sqlite::SqlitePoolOptions::new()
        .max_connections(1)
        .connect("sqlite::memory:")
        .await
        .unwrap();
    sqlx::raw_sql(include_str!("../migrations/0001_init.sql"))
        .execute(&pool)
        .await
        .unwrap();
    for (name, model) in [
        ("Poecile atricapillus", "birdnet-v2.4"),
        ("Dog", "birdnet-v2.4"),
        ("Siren", "birdnet-v2.4"),
        ("Human vocal", "birdnet-v2.4"),
        ("Alces alces", "perch-v2"),
        ("Dog", "perch-v2"),
        ("Frog", "perch-v2"),
        ("Car_passing_by", "perch-v2"),
        ("Rain", "perch-v2"),
    ] {
        sqlx::query(
            "INSERT INTO detections (detected_at_utc, local_date, local_hour, scientific_name, \
             common_name, confidence, source_id, model_id) \
             VALUES ('2026-06-01T12:00:00.000000Z', '2026-06-01', 8, ?, ?, 0.9, 'mic0', ?)",
        )
        .bind(name)
        .bind(name)
        .bind(model)
        .execute(&pool)
        .await
        .unwrap();
    }
    sqlx::raw_sql(include_str!("../migrations/0002_detection_kind.sql"))
        .execute(&pool)
        .await
        .unwrap();
    let kinds: Vec<(String, String)> =
        sqlx::query_as("SELECT scientific_name, kind FROM detections ORDER BY id")
            .fetch_all(&pool)
            .await
            .unwrap();
    let events: Vec<&str> = kinds
        .iter()
        .filter(|(_, k)| k == "sound_event")
        .map(|(n, _)| n.as_str())
        .collect();
    assert_eq!(events, ["Siren", "Human vocal", "Car_passing_by", "Rain"]);
}

#[tokio::test]
async fn retention_plan_and_clear() {
    let (_dir, store) = open().await;
    let now = utc(2026, 9, 15, 12, 0);
    let mb = 1024 * 1024;
    let day = |d: i64| now - TimeDelta::days(d);

    // Same species, same local day 20 days ago: the 0.95 one is the day's best (exempt).
    let old_best = store
        .insert(&det("A a", "Alpha", 0.95, day(20)))
        .await
        .unwrap();
    let old_other = store
        .insert(&det("A a", "Alpha", 0.80, day(20) + TimeDelta::minutes(5)))
        .await
        .unwrap();
    // Two species sharing one clip (same window) 3 days ago.
    let shared = store
        .insert_many(&[
            det("B b", "Beta", 0.9, day(3)),
            det("C c", "Gamma", 0.8, day(3)),
        ])
        .await
        .unwrap();
    // Recent clips, one species per day so each is its day's best.
    let recent1 = store
        .insert(&det("A a", "Alpha", 0.72, day(2)))
        .await
        .unwrap();
    let recent2 = store
        .insert(&det("A a", "Alpha", 0.71, day(2) + TimeDelta::minutes(1)))
        .await
        .unwrap();

    store
        .set_clip(&[old_best], Some(&clip("old_best.wav", 2 * mb)))
        .await
        .unwrap();
    store
        .set_clip(&[old_other], Some(&clip("old_other.wav", 2 * mb)))
        .await
        .unwrap();
    store
        .set_clip(&shared, Some(&clip("shared.wav", 3 * mb)))
        .await
        .unwrap();
    store
        .set_clip(&[recent1], Some(&clip("recent1.wav", 3 * mb)))
        .await
        .unwrap();
    store
        .set_clip(&[recent2], Some(&clip("recent2.wav", 3 * mb)))
        .await
        .unwrap();

    assert_eq!(
        store.total_clip_bytes().await.unwrap(),
        13 * mb,
        "shared clip counted once"
    );
    assert_eq!(store.stored_clips().await.unwrap().len(), 5);
    let exempt = store.exempt_clip_paths(1).await.unwrap();
    assert!(
        exempt.contains("old_best.wav")
            && exempt.contains("shared.wav")
            && exempt.contains("recent1.wav")
    );
    assert!(!exempt.contains("old_other.wav") && !exempt.contains("recent2.wav"));

    let policy = RetentionConfig {
        clip_max_age_days: 14,
        clip_max_total_mb: 8,
        keep_best_per_species_per_day: 1,
        ..RetentionConfig::default()
    };
    let plan = store.clips_to_purge(&policy, now).await.unwrap();
    let got: Vec<_> = plan
        .iter()
        .map(|c| (c.clip_path.as_str(), c.reason))
        .collect();
    // Age removes old_other (2 MB) → 11 MB left; only recent2 is non-exempt → 8 MB.
    assert_eq!(
        got,
        [
            ("old_other.wav", PurgeReason::Age),
            ("recent2.wav", PurgeReason::Size)
        ]
    );

    for c in &plan {
        assert_eq!(store.clear_clip(&c.clip_path).await.unwrap(), 1);
    }
    assert_eq!(store.total_clip_bytes().await.unwrap(), 8 * mb);
    assert!(
        store.clips_to_purge(&policy, now).await.unwrap().is_empty(),
        "plan is idempotent"
    );
    let row = store
        .get(old_other)
        .await
        .unwrap()
        .expect("rows survive clip purge");
    assert_eq!(
        (row.clip_path, row.clip_bytes, row.spectrogram_path),
        (None, None, None)
    );
    assert_eq!(
        store.clear_clip("shared.wav").await.unwrap(),
        2,
        "every row using the clip"
    );

    assert_eq!(store.delete_detections_before(day(10)).await.unwrap(), 2);
    assert!(store.get(old_best).await.unwrap().is_none());
    let next = store.insert(&det("D d", "Delta", 0.9, now)).await.unwrap();
    assert!(next > recent2, "ids are never reused after deletes");
}

/// The review queue: one recording per rare or new species that nobody has confirmed, the most
/// recently heard species first; reviews move the queue along.
#[tokio::test]
async fn review_queue_picks_rare_and_new_unconfirmed_species() {
    use birdsong_store::{CheckReason, Review};
    let (_dir, store) = open().await;
    let t0 = utc(2026, 6, 1, 12, 0);
    let new_since = t0 - TimeDelta::days(7);
    let mut n = 0;
    // Insert one detection, with a recording when `with_clip`; returns its id.
    let mut add = async |d: Detection, with_clip: bool| {
        let id = store.insert(&d).await.unwrap();
        if with_clip {
            n += 1;
            store
                .set_clip(&[id], Some(&clip(&format!("c{n}.wav"), 10)))
                .await
                .unwrap();
        }
        id
    };
    let at = |days: i64, minutes: i64| t0 - TimeDelta::days(days) + TimeDelta::minutes(minutes);

    // Rare: the most confident detection that has a recording.
    add(det("R r", "Rare", 0.5, at(20, 0)), true).await;
    add(det("R r", "Rare", 0.8, at(20, 1)), false).await;
    let rare_pick = add(det("R r", "Rare", 0.7, at(3, 0)), true).await;
    // Common and long known: not queued.
    for i in 0..12 {
        add(det("O o", "Old", 0.9, at(30, i)), true).await;
    }
    // Common but new: queued, as new.
    let mut new_ids = Vec::new();
    for i in 0..12 {
        let conf = if i == 5 { 0.95 } else { 0.6 };
        new_ids.push(add(det("N n", "New", conf, at(2, i)), true).await);
    }
    // Rare but confirmed by a review: not queued.
    let confirmed = add(det("C c", "Confirmed", 0.9, at(1, 0)), true).await;
    add(det("C c", "Confirmed", 0.5, at(1, 1)), true).await;
    store
        .set_review(confirmed, Some(Review::Correct))
        .await
        .unwrap();
    // Rare, best recording already marked wrong: the next one is picked.
    let wrong = add(det("W w", "Wrong once", 0.9, at(10, 0)), true).await;
    let wrong_next = add(det("W w", "Wrong once", 0.6, at(10, 1)), true).await;
    store.set_review(wrong, Some(Review::Wrong)).await.unwrap();
    // Rare without any recording, and rare with every recording marked wrong: nothing to play.
    add(det("X x", "No recording", 0.9, at(0, 0)), false).await;
    let all_wrong = add(det("A a", "All wrong", 0.9, at(0, 1)), true).await;
    store
        .set_review(all_wrong, Some(Review::Wrong))
        .await
        .unwrap();
    // Sound events are not species to check.
    let mut siren = det("Siren", "Siren", 0.9, at(0, 2));
    siren.kind = DetectionKind::SoundEvent;
    add(siren, true).await;
    // Equal confidence: the newer detection wins, as in the species summary.
    add(det("T t", "Tie", 0.6, at(15, 0)), true).await;
    let tie_pick = add(det("T t", "Tie", 0.6, at(15, 1)), true).await;

    let queue = store.review_queue(10, new_since).await.unwrap();
    let got: Vec<(&str, i64, CheckReason, u64)> = queue
        .iter()
        .map(|c| {
            (
                c.detection.common_name.as_str(),
                c.detection.id,
                c.reason,
                c.species_total,
            )
        })
        .collect();
    assert_eq!(
        got,
        [
            ("New", new_ids[5], CheckReason::New, 12),
            ("Rare", rare_pick, CheckReason::Rare, 3),
            ("Wrong once", wrong_next, CheckReason::Rare, 2),
            ("Tie", tie_pick, CheckReason::Rare, 2),
        ],
        "most recently heard species first"
    );
    let rare = &queue[1];
    assert_eq!(rare.species_first_seen, at(20, 0));
    assert_eq!(rare.species_last_seen, at(3, 0));
    assert!(rare.detection.clip_path.is_some());

    // Confirming a species takes it out; a wrong verdict brings up its next recording.
    store
        .set_review(rare_pick, Some(Review::Correct))
        .await
        .unwrap();
    store
        .set_review(new_ids[5], Some(Review::Wrong))
        .await
        .unwrap();
    let queue = store.review_queue(10, new_since).await.unwrap();
    let names: Vec<&str> = queue
        .iter()
        .map(|c| c.detection.common_name.as_str())
        .collect();
    assert_eq!(names, ["New", "Wrong once", "Tie"]);
    assert_eq!(queue[0].detection.id, new_ids[11], "newest of the 0.6 ties");

    // A lower rare limit leaves only the new species.
    let queue = store.review_queue(1, new_since).await.unwrap();
    assert_eq!(queue.len(), 1);
    assert_eq!(queue[0].reason, CheckReason::New);
}

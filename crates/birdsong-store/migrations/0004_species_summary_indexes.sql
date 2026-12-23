-- The species summary (dashboard table, /species, /metrics) read every detection with two window
-- functions: 1.7 s on a Raspberry Pi 4 at 94 000 detections, rerun after each new detection.
-- With these it is one pass over a covering index plus two index lookups per species (0.1 s).
CREATE INDEX idx_detections_species_summary ON detections(scientific_name, kind, detected_at_utc, confidence);
CREATE INDEX idx_detections_species_best ON detections(scientific_name, confidence DESC, id DESC);
CREATE INDEX idx_detections_species_best_clip ON detections(scientific_name, confidence DESC, id DESC)
    WHERE clip_path IS NOT NULL;

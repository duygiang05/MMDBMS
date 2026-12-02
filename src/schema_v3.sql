-- Compact v3 schema: three core tables are created by build_database.py.
CREATE TABLE IF NOT EXISTS gallery_masks (
    image_id INTEGER PRIMARY KEY REFERENCES images(id) ON DELETE CASCADE,
    mask_png BLOB NOT NULL,
    image_sha256 TEXT NOT NULL CHECK(length(image_sha256)=64),
    mask_sha256 TEXT NOT NULL CHECK(length(mask_sha256)=64),
    mask_area INTEGER NOT NULL CHECK(mask_area>0),
    method TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
CREATE TABLE IF NOT EXISTS index_versions (
    version_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    base_signature_sha256 TEXT NOT NULL CHECK(length(base_signature_sha256)=64),
    texture_signature_sha256 TEXT NOT NULL CHECK(length(texture_signature_sha256)=64),
    dataset_sha256 TEXT NOT NULL CHECK(length(dataset_sha256)=64),
    image_count INTEGER NOT NULL CHECK(image_count>0),
    feature_count INTEGER NOT NULL CHECK(feature_count>0),
    mask_count INTEGER NOT NULL CHECK(mask_count>0),
    total_dimensions INTEGER NOT NULL CHECK(total_dimensions=2001),
    active INTEGER NOT NULL CHECK(active IN (0,1))
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_one_active_v3 ON index_versions(active) WHERE active=1;
CREATE TABLE IF NOT EXISTS index_entries (
    version_id TEXT NOT NULL REFERENCES index_versions(version_id),
    image_id INTEGER NOT NULL REFERENCES images(id),
    filename TEXT NOT NULL,
    image_sha256 TEXT NOT NULL CHECK(length(image_sha256)=64),
    mask_sha256 TEXT NOT NULL CHECK(length(mask_sha256)=64),
    feature_sha256 TEXT NOT NULL CHECK(length(feature_sha256)=64),
    raw_vector TEXT NOT NULL CHECK(json_valid(raw_vector) AND json_array_length(raw_vector)=2001),
    PRIMARY KEY(version_id,image_id)
);
CREATE TRIGGER IF NOT EXISTS trg_index_entries_no_update BEFORE UPDATE ON index_entries
BEGIN SELECT RAISE(ABORT,'published snapshot cannot be edited'); END;
CREATE TRIGGER IF NOT EXISTS trg_index_entries_no_delete BEFORE DELETE ON index_entries
BEGIN SELECT RAISE(ABORT,'published snapshot cannot be deleted'); END;
CREATE TRIGGER IF NOT EXISTS trg_index_versions_protect BEFORE UPDATE OF
    version_id,created_at,base_signature_sha256,texture_signature_sha256,dataset_sha256,
    image_count,feature_count,mask_count,total_dimensions ON index_versions
BEGIN SELECT RAISE(ABORT,'published version metadata cannot be edited'); END;
CREATE TRIGGER IF NOT EXISTS trg_v3_features_insert_dimensions BEFORE INSERT ON features
WHEN json_array_length(CASE WHEN json_valid(NEW.hsv_hist) THEN NEW.hsv_hist ELSE '[]' END)<>192
  OR json_array_length(CASE WHEN json_valid(NEW.color_moments) THEN NEW.color_moments ELSE '[]' END)<>9
  OR json_array_length(CASE WHEN json_valid(NEW.spatial_hsv) THEN NEW.spatial_hsv ELSE '[]' END)<>1152
  OR json_array_length(CASE WHEN json_valid(NEW.region_pixel_counts) THEN NEW.region_pixel_counts ELSE '[]' END)<>6
  OR json_array_length(CASE WHEN json_valid(NEW.contour_profile) THEN NEW.contour_profile ELSE '[]' END)<>256
  OR json_array_length(CASE WHEN json_valid(NEW.fourier_descriptor) THEN NEW.fourier_descriptor ELSE '[]' END)<>10
  OR (NEW.glcm IS NOT NULL AND json_array_length(CASE WHEN json_valid(NEW.glcm) THEN NEW.glcm ELSE '[]' END)<>320)
  OR (NEW.uniform_lbp IS NOT NULL AND json_array_length(CASE WHEN json_valid(NEW.uniform_lbp) THEN NEW.uniform_lbp ELSE '[]' END)<>59)
  OR (NEW.glcm_pair_counts IS NOT NULL AND json_array_length(CASE WHEN json_valid(NEW.glcm_pair_counts) THEN NEW.glcm_pair_counts ELSE '[]' END)<>64)
  OR (NEW.glcm_fallback_count IS NOT NULL AND NEW.glcm_fallback_count NOT BETWEEN 0 AND 64)
  OR (NEW.lbp_valid_centers IS NOT NULL AND NEW.lbp_valid_centers<0)
BEGIN SELECT RAISE(ABORT,'v3 feature dimensions invalid'); END;
CREATE TRIGGER IF NOT EXISTS trg_v3_features_update_dimensions BEFORE UPDATE ON features
WHEN json_array_length(CASE WHEN json_valid(NEW.hsv_hist) THEN NEW.hsv_hist ELSE '[]' END)<>192
  OR json_array_length(CASE WHEN json_valid(NEW.color_moments) THEN NEW.color_moments ELSE '[]' END)<>9
  OR json_array_length(CASE WHEN json_valid(NEW.spatial_hsv) THEN NEW.spatial_hsv ELSE '[]' END)<>1152
  OR json_array_length(CASE WHEN json_valid(NEW.region_pixel_counts) THEN NEW.region_pixel_counts ELSE '[]' END)<>6
  OR json_array_length(CASE WHEN json_valid(NEW.contour_profile) THEN NEW.contour_profile ELSE '[]' END)<>256
  OR json_array_length(CASE WHEN json_valid(NEW.fourier_descriptor) THEN NEW.fourier_descriptor ELSE '[]' END)<>10
  OR (NEW.glcm IS NOT NULL AND json_array_length(CASE WHEN json_valid(NEW.glcm) THEN NEW.glcm ELSE '[]' END)<>320)
  OR (NEW.uniform_lbp IS NOT NULL AND json_array_length(CASE WHEN json_valid(NEW.uniform_lbp) THEN NEW.uniform_lbp ELSE '[]' END)<>59)
  OR (NEW.glcm_pair_counts IS NOT NULL AND json_array_length(CASE WHEN json_valid(NEW.glcm_pair_counts) THEN NEW.glcm_pair_counts ELSE '[]' END)<>64)
  OR (NEW.glcm_fallback_count IS NOT NULL AND NEW.glcm_fallback_count NOT BETWEEN 0 AND 64)
  OR (NEW.lbp_valid_centers IS NOT NULL AND NEW.lbp_valid_centers<0)
BEGIN SELECT RAISE(ABORT,'v3 feature dimensions invalid'); END;
CREATE TRIGGER IF NOT EXISTS trg_features_insert_unpublish AFTER INSERT ON features
BEGIN UPDATE index_versions SET active=0 WHERE active=1; END;
CREATE TRIGGER IF NOT EXISTS trg_features_update_unpublish AFTER UPDATE ON features
BEGIN UPDATE index_versions SET active=0 WHERE active=1; END;
CREATE TRIGGER IF NOT EXISTS trg_features_delete_unpublish AFTER DELETE ON features
BEGIN UPDATE index_versions SET active=0 WHERE active=1; END;
CREATE TRIGGER IF NOT EXISTS trg_images_insert_unpublish AFTER INSERT ON images
BEGIN UPDATE index_versions SET active=0 WHERE active=1; END;
CREATE TRIGGER IF NOT EXISTS trg_images_update_unpublish AFTER UPDATE ON images
BEGIN UPDATE index_versions SET active=0 WHERE active=1; END;
CREATE TRIGGER IF NOT EXISTS trg_images_delete_unpublish AFTER DELETE ON images
BEGIN UPDATE index_versions SET active=0 WHERE active=1; END;
CREATE TRIGGER IF NOT EXISTS trg_masks_insert_unpublish AFTER INSERT ON gallery_masks
BEGIN UPDATE index_versions SET active=0 WHERE active=1; END;
CREATE TRIGGER IF NOT EXISTS trg_masks_update_unpublish AFTER UPDATE ON gallery_masks
BEGIN UPDATE index_versions SET active=0 WHERE active=1; END;
CREATE TRIGGER IF NOT EXISTS trg_masks_delete_unpublish AFTER DELETE ON gallery_masks
BEGIN UPDATE index_versions SET active=0 WHERE active=1; END;
CREATE TABLE IF NOT EXISTS retrieval_history (
    query_id INTEGER PRIMARY KEY,
    version_id TEXT NOT NULL REFERENCES index_versions(version_id),
    weighting_mode TEXT NOT NULL,
    query_filename TEXT NOT NULL,
    query_sha256 TEXT NOT NULL CHECK(length(query_sha256)=64),
    query_path TEXT NOT NULL,
    query_vector_json TEXT CHECK(query_vector_json IS NULL OR
        (json_valid(query_vector_json) AND json_array_length(query_vector_json)=2001)),
    query_vector_sha256 TEXT CHECK(query_vector_sha256 IS NULL OR length(query_vector_sha256)=64),
    preprocessing_mode TEXT NOT NULL CHECK(preprocessing_mode IN ('white','rmbg')),
    preprocessing_json TEXT NOT NULL CHECK(json_valid(preprocessing_json)),
    weights_json TEXT NOT NULL CHECK(json_valid(weights_json)),
    scales_json TEXT NOT NULL CHECK(json_valid(scales_json)),
    execution_ms REAL CHECK(execution_ms>=0),
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    CHECK((query_vector_json IS NULL)=(query_vector_sha256 IS NULL))
);
CREATE INDEX IF NOT EXISTS idx_retrieval_recent ON retrieval_history(created_at DESC);
CREATE TABLE IF NOT EXISTS retrieval_results (
    query_id INTEGER NOT NULL REFERENCES retrieval_history(query_id) ON DELETE CASCADE,
    rank INTEGER NOT NULL CHECK(rank BETWEEN 1 AND 5),
    image_id INTEGER NOT NULL REFERENCES images(id),
    raw_distances_json TEXT NOT NULL CHECK(json_valid(raw_distances_json)),
    normalized_distances_json TEXT NOT NULL CHECK(json_valid(normalized_distances_json)),
    contributions_json TEXT NOT NULL CHECK(json_valid(contributions_json)),
    total_distance REAL NOT NULL CHECK(total_distance>=0),
    similarity_percent REAL NOT NULL CHECK(similarity_percent BETWEEN 0 AND 100),
    PRIMARY KEY(query_id,rank)
);
CREATE TABLE IF NOT EXISTS evaluation_runs (
    evaluation_id INTEGER PRIMARY KEY,
    version_id TEXT NOT NULL REFERENCES index_versions(version_id),
    method TEXT NOT NULL,
    query_count INTEGER NOT NULL CHECK(query_count>0),
    top1 REAL NOT NULL CHECK(top1 BETWEEN 0 AND 1),
    hit_at_5 REAL NOT NULL CHECK(hit_at_5 BETWEEN 0 AND 1),
    precision_at_5 REAL NOT NULL CHECK(precision_at_5 BETWEEN 0 AND 1),
    recall_at_5 REAL NOT NULL CHECK(recall_at_5 BETWEEN 0 AND 1),
    map_at_5 REAL NOT NULL CHECK(map_at_5 BETWEEN 0 AND 1),
    mrr_at_5 REAL NOT NULL CHECK(mrr_at_5 BETWEEN 0 AND 1),
    csv_path TEXT NOT NULL,
    evaluation_rule TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
CREATE INDEX IF NOT EXISTS idx_evaluation_recent ON evaluation_runs(created_at DESC);
CREATE VIEW IF NOT EXISTS v_fish_dataset AS
SELECT i.id AS image_id, i.filename,
       i.width, i.height, i.mask_area,
       ROUND(1.0 * i.mask_area / (i.width * i.height), 4) AS mask_fraction,
       i.bbox_x0, i.bbox_y0, i.bbox_x1, i.bbox_y1,
       f.hsv_hist, f.color_moments, f.spatial_hsv, f.region_pixel_counts,
       f.aspect_ratio, f.solidity, f.extent, f.hull_area,
       f.contour_profile, f.fourier_descriptor, f.f1_abs,
       f.glcm, f.uniform_lbp, f.glcm_pair_counts,
       f.lbp_valid_centers, f.glcm_fallback_count
FROM images AS i JOIN features AS f ON f.image_id=i.id;
CREATE VIEW IF NOT EXISTS v_feature_quality AS
SELECT image_id, filename, mask_area, mask_fraction,
       json_array_length(hsv_hist) AS hsv_dim,
       json_array_length(color_moments) AS moments_dim,
       json_array_length(spatial_hsv) AS spatial_dim,
       3 AS geometry_dim,
       json_array_length(contour_profile) AS profile_dim,
       json_array_length(fourier_descriptor) AS fourier_dim,
       json_array_length(glcm) AS glcm_dim,
       json_array_length(uniform_lbp) AS lbp_dim,
       glcm_fallback_count,
       CASE WHEN json_array_length(hsv_hist)=192
                 AND json_array_length(color_moments)=9
                 AND json_array_length(spatial_hsv)=1152
                 AND json_array_length(contour_profile)=256
                 AND json_array_length(fourier_descriptor)=10
                 AND json_array_length(glcm)=320
                 AND json_array_length(uniform_lbp)=59
                 AND json_array_length(region_pixel_counts)=6
                 AND json_array_length(glcm_pair_counts)=64
                 AND glcm_fallback_count BETWEEN 0 AND 64
                 AND lbp_valid_centers >= 0
            THEN 1 ELSE 0 END AS complete_v3
FROM v_fish_dataset;
CREATE VIEW IF NOT EXISTS v_retrieval_top5 AS
SELECT h.query_id, h.created_at, h.version_id, h.query_filename,
       h.preprocessing_mode, h.weighting_mode, r.rank, i.filename AS result_filename,
       r.total_distance, r.similarity_percent,
       r.raw_distances_json, r.normalized_distances_json, r.contributions_json
FROM retrieval_history h JOIN retrieval_results r ON r.query_id=h.query_id
JOIN images i ON i.id=r.image_id;
CREATE VIEW IF NOT EXISTS v_index_overview AS
SELECT v.version_id, v.created_at, v.active, v.image_count, v.feature_count,
       v.mask_count, v.total_dimensions,
       (SELECT COUNT(*) FROM index_entries e WHERE e.version_id=v.version_id) AS snapshot_count,
       v.dataset_sha256
FROM index_versions v;

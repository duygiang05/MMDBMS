-- V3 core tables. V1/V2 continue to use build_database.SCHEMA unchanged.
PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS configuration (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS images (
    id INTEGER PRIMARY KEY,
    filename TEXT NOT NULL UNIQUE CHECK(length(trim(filename))>0),
    width INTEGER NOT NULL CHECK(width=640),
    height INTEGER NOT NULL CHECK(height=320),
    mask_area INTEGER NOT NULL CHECK(mask_area>0 AND mask_area<=width*height),
    bbox_x0 INTEGER NOT NULL CHECK(bbox_x0>=0 AND bbox_x0<width),
    bbox_y0 INTEGER NOT NULL CHECK(bbox_y0>=0 AND bbox_y0<height),
    bbox_x1 INTEGER NOT NULL CHECK(bbox_x1>bbox_x0 AND bbox_x1<=width),
    bbox_y1 INTEGER NOT NULL CHECK(bbox_y1>bbox_y0 AND bbox_y1<=height)
);
CREATE TABLE IF NOT EXISTS features (
    image_id INTEGER PRIMARY KEY REFERENCES images(id) ON DELETE CASCADE,
    hsv_hist TEXT NOT NULL,
    color_moments TEXT NOT NULL,
    spatial_hsv TEXT NOT NULL,
    region_pixel_counts TEXT NOT NULL,
    aspect_ratio REAL NOT NULL,
    solidity REAL NOT NULL,
    extent REAL NOT NULL,
    hull_area INTEGER NOT NULL,
    contour_profile TEXT NOT NULL,
    fourier_descriptor TEXT NOT NULL,
    f1_abs REAL NOT NULL
);

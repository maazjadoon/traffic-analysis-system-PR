-- Pure PostgreSQL Schema DDL for Pakistani/Indian Traffic Analysis System

-- Enable UUID extension if not already present
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- Define custom types
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_type WHERE typname = 'processing_status') THEN
        CREATE TYPE processing_status AS ENUM ('pending', 'processing', 'done', 'failed');
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_type WHERE typname = 'crossing_direction') THEN
        CREATE TYPE crossing_direction AS ENUM ('A_TO_B', 'B_TO_A');
    END IF;
END$$;

-- 1. Videos table
CREATE TABLE IF NOT EXISTS videos (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    filename VARCHAR(255) NOT NULL,
    filepath VARCHAR(512) NOT NULL,
    status processing_status NOT NULL DEFAULT 'pending',
    fps REAL,
    duration_sec REAL,
    frame_count INTEGER,
    uploaded_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    processed_at TIMESTAMP WITH TIME ZONE
);

-- 2. Drawn Paths table (polylines)
CREATE TABLE IF NOT EXISTS drawn_paths (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    video_id UUID NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    label VARCHAR(100) NOT NULL,
    coordinates JSONB NOT NULL, -- Array of {x, y} coordinates representing the polyline
    direction_a_label VARCHAR(100) NOT NULL,
    direction_b_label VARCHAR(100) NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_drawn_paths_video_id ON drawn_paths(video_id);

-- 3. Vehicles table (tracked targets)
CREATE TABLE IF NOT EXISTS vehicles (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    video_id UUID NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    track_id INTEGER NOT NULL,
    class_name VARCHAR(50) NOT NULL,
    confidence_avg REAL NOT NULL,
    first_seen_frame INTEGER NOT NULL,
    last_seen_frame INTEGER,
    UNIQUE (video_id, track_id)
);
CREATE INDEX IF NOT EXISTS idx_vehicles_video_track ON vehicles(video_id, track_id);
CREATE INDEX IF NOT EXISTS idx_vehicles_class ON vehicles(class_name);

-- 4. Trajectories table (spatiotemporal paths)
CREATE TABLE IF NOT EXISTS trajectories (
    id BIGSERIAL PRIMARY KEY,
    vehicle_id UUID NOT NULL REFERENCES vehicles(id) ON DELETE CASCADE,
    frame_no INTEGER NOT NULL,
    cx REAL NOT NULL,
    cy REAL NOT NULL,
    timestamp_ms INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_trajectories_vehicle_frame ON trajectories(vehicle_id, frame_no);

-- 5. Path Crossings table
CREATE TABLE IF NOT EXISTS path_crossings (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    vehicle_id UUID NOT NULL REFERENCES vehicles(id) ON DELETE CASCADE,
    path_id UUID NOT NULL REFERENCES drawn_paths(id) ON DELETE CASCADE,
    direction crossing_direction NOT NULL,
    frame_no INTEGER NOT NULL,
    crossed_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_path_crossings_path ON path_crossings(path_id);
CREATE INDEX IF NOT EXISTS idx_path_crossings_vehicle ON path_crossings(vehicle_id);
CREATE INDEX IF NOT EXISTS idx_path_crossings_crossed_at ON path_crossings(crossed_at);

-- 6. Path Flow table (transitions between paths)
CREATE TABLE IF NOT EXISTS path_flow (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    vehicle_id UUID NOT NULL REFERENCES vehicles(id) ON DELETE CASCADE,
    from_path_id UUID REFERENCES drawn_paths(id) ON DELETE SET NULL,
    to_path_id UUID NOT NULL REFERENCES drawn_paths(id) ON DELETE CASCADE,
    crossed_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_path_flow_transition ON path_flow(from_path_id, to_path_id);
CREATE INDEX IF NOT EXISTS idx_path_flow_vehicle ON path_flow(vehicle_id);

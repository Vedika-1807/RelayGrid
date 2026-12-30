-- Add nullable, indexed self-referential foreign key for replay lineage.
ALTER TABLE events
    ADD COLUMN IF NOT EXISTS replayed_from_event_id UUID NULL;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conname = 'fk_events_replayed_from_event_id'
    ) THEN
        ALTER TABLE events
            ADD CONSTRAINT fk_events_replayed_from_event_id
            FOREIGN KEY (replayed_from_event_id)
            REFERENCES events(id)
            ON DELETE SET NULL;
    END IF;
END $$;

CREATE INDEX IF NOT EXISTS ix_events_replayed_from_event_id
    ON events (replayed_from_event_id);

-- +goose Up

-- The sources a person chose for one question. NULL means every source the
-- run's workspace has, which is what every run before this column meant. The
-- worker reads it when it builds the run's tool list, on the first execution
-- and again on a resume, so a paused run comes back with the same tools.
ALTER TABLE agent_runs ADD COLUMN sources text[];
ALTER TABLE agent_runs ADD CONSTRAINT agent_runs_sources_check
    CHECK (sources IS NULL OR (cardinality(sources) > 0 AND sources <@ ARRAY['jira', 'notion', 'gmail']));

-- +goose Down
ALTER TABLE agent_runs DROP CONSTRAINT agent_runs_sources_check;
ALTER TABLE agent_runs DROP COLUMN sources;

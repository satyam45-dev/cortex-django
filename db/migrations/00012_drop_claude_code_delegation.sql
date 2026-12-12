-- +goose Up

-- Removes the Claude Code delegation feature added in 00009.
DROP TABLE IF EXISTS code_runners;
-- Rows with the removed source would violate the narrowed check; they go first.
DELETE FROM agent_actions WHERE source = 'claude_code';
ALTER TABLE agent_actions DROP CONSTRAINT agent_actions_source_check;
ALTER TABLE agent_actions ADD CONSTRAINT agent_actions_source_check
    CHECK (source IN ('gmail', 'jira', 'notion'));

-- +goose Down
ALTER TABLE agent_actions DROP CONSTRAINT agent_actions_source_check;
ALTER TABLE agent_actions ADD CONSTRAINT agent_actions_source_check
    CHECK (source IN ('gmail', 'jira', 'notion', 'claude_code'));

CREATE TABLE code_runners (
    id             uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id        uuid        NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    name           text        NOT NULL,
    repos          text[]      NOT NULL,
    claude_version text,
    last_seen_at   timestamptz NOT NULL DEFAULT now(),
    created_at     timestamptz NOT NULL DEFAULT now(),
    UNIQUE (user_id, name)
);

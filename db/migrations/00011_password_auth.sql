-- +goose Up
-- Email and password sign-in, beside Google. A password is only ever set
-- through a link mailed to the address, so holding a password proves the
-- mailbox, the same thing a Google sign-in proves. Without that, anyone could
-- register a stranger's address first and share the account when its owner
-- later signs in with Google.
--
-- The hash lives in its own table, not on users, so loading a user never
-- loads a password hash with it.
CREATE TABLE user_passwords (
    user_id    uuid        PRIMARY KEY REFERENCES users (id) ON DELETE CASCADE,
    hash       text        NOT NULL,
    updated_at timestamptz NOT NULL DEFAULT now()
);

-- One row per mailed "set your password" link, for new accounts and forgotten
-- passwords alike. Keyed by the token's SHA-256, like sessions, and by email
-- rather than user id because a new account has no user row until the link is
-- used.
CREATE TABLE password_links (
    token_hash bytea       PRIMARY KEY,
    email      text        NOT NULL,
    expires_at timestamptz NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX password_links_email_idx ON password_links (email, created_at);

-- +goose Down
DROP TABLE IF EXISTS password_links;
DROP TABLE IF EXISTS user_passwords;

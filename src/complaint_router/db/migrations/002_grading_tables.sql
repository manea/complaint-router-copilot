-- Persisted two-grader blind rubric scores and second-annotator Twitter-50 labels.

CREATE TABLE IF NOT EXISTS study_rubric_grades (
    blind_id TEXT NOT NULL,
    grader_id TEXT NOT NULL,
    resolves_issue INTEGER NOT NULL CHECK (resolves_issue BETWEEN 1 AND 5),
    follows_policy INTEGER NOT NULL CHECK (follows_policy BETWEEN 1 AND 5),
    tone INTEGER NOT NULL CHECK (tone BETWEEN 1 AND 5),
    graded_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (blind_id, grader_id)
);

CREATE TABLE IF NOT EXISTS twitter_annotations (
    tweet_id TEXT NOT NULL,
    annotator_id TEXT NOT NULL,
    assigned_queue TEXT NOT NULL,
    annotated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tweet_id, annotator_id)
);
